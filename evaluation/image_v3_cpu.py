"""V3 inference for the research router, including uncached uploads."""
from io import BytesIO
from hashlib import sha256
from zipfile import ZipFile
import joblib
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from evaluation.image_v5 import BASE, ROOT
from training.image_embeddings import WEIGHT


class SmallDetector:
    def __init__(self, device='cpu'):
        import timm
        from safetensors.torch import load_file
        self.device = device
        bundle = (BASE/'image-v3/47c17fba20c3/ClaimVen-Image-V3.zip').read_bytes()
        if sha256(bundle).hexdigest() != '515bcff08889dabfd400163e4eb1940533848cfa58d172dacc8d4c0b635c6fbf':
            raise ValueError('Unexpected V3 archive')
        self.cnn = nn.Sequential(
            nn.Conv2d(3,24,3,padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(24,32,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(32,1)).eval()
        linear = BASE/'image-v53/v3-linear.npz'
        self.linear = None
        with ZipFile(BytesIO(bundle)) as z:
            if linear.is_file():
                data = linear.read_bytes()
                if sha256(data).hexdigest() != '7439e9e93e8a6d32f1a9ef51376145db1a09c44d6565f2015d933a2271385ecc':
                    raise ValueError('Unexpected V3 linear coefficients')
                with np.load(BytesIO(data),allow_pickle=False) as arrays:
                    self.linear = arrays['w'],float(arrays['b'])
            else:
                self.fusion,self.calibrator = joblib.load(BytesIO(z.read('fusion.joblib')))
            self.cnn.load_state_dict(torch.load(BytesIO(z.read('residual.pt')),map_location='cpu',weights_only=True))
        dino = BASE/'dino-v3.safetensors'
        cf = ROOT/'data/cache/models--OwensLab--commfor-model-384/blobs'/WEIGHT
        if sha256(dino.read_bytes()).hexdigest() != '04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081' or sha256(cf.read_bytes()).hexdigest()!=WEIGHT:
            raise ValueError('Unexpected vision weights')
        self.dino = timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,dynamic_img_size=True,num_classes=0).eval()
        self.dino.load_state_dict(load_file(str(dino)))
        self.cf = timm.create_model('vit_small_patch16_384.augreg_in21k_ft_in1k',pretrained=False,num_classes=1).eval()
        self.cf.load_state_dict({k.removeprefix('vit.'):v for k,v in load_file(str(cf)).items()})
        def transform(size,crop):
            return T.Compose([T.Resize(size),T.CenterCrop(crop),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.dprep,self.cprep = transform(256,224),transform(440,384)
        for module in (self.dino, self.cf, self.cnn):
            module.to(device)

    @torch.inference_mode()
    def __call__(self, raw):
        with Image.open(BytesIO(raw)) as source:
            im = source.convert('RGB')
        x = self.dprep(im)[None].to(self.device)
        hidden = self.cf.forward_features(self.cprep(im)[None].to(self.device))
        pixels = F.interpolate(x,size=(32,32),mode='area')
        bands = F.adaptive_avg_pool2d(torch.fft.rfft2(pixels).abs().log1p(),(6,6)).flatten(1)
        pixels = pixels.half().float()
        noise = self.cnn(pixels-F.avg_pool2d(pixels,3,1,1,count_include_pad=False))
        vector = torch.cat([self.dino(x),self.cf.forward_head(hidden,pre_logits=True),
                            self.cf.forward_head(hidden),bands,noise],dim=1).cpu().numpy()
        if self.linear is not None:
            from scipy.special import expit
            weights,bias = self.linear
            return float(expit(vector[0]@weights+bias))
        logits = self.fusion.decision_function(vector)[:,None]
        return self.calibrator.predict_proba(logits)[0,1]
