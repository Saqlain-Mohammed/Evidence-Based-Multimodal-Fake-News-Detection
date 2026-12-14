"""Frozen backbones for the public-data experiments. No network access at inference."""
import hashlib
import io
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image
import torch

REPOS = {
    'text': ('microsoft/deberta-v3-small','a36c739020e01763fe789b4b85e2df55d6180012'),
    'image': ('OwensLab/commfor-model-384','6076002bf0d9dd37537f965ee2f06f826c333b61'),
    'video': ('google/siglip-base-patch16-224','7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed'),
    'audio': ('facebook/wav2vec2-xls-r-300m','1a640f32ac3e39899438a2931f9924c02f080a54'),
    'aasist': ('SpeechAntiSpoofingBenchmarks/W2V2-AASIST','28cd1839f4b5c85ba7c5f09c2e12c3b1a835c4cc')
}


def style(text):
    words = re.findall(r"\w+",text.lower())
    n = max(1,len(words))
    lengths = [len(word) for word in words] or [0]
    return [len(set(words))/n, np.mean(lengths),np.std(lengths),
            sum(c.isupper() for c in text)/n, sum(c.isdigit() for c in text)/n,
            *[text.count(c)/n for c in '.,;:!?\n-()']]


class Features:
    def __init__(self, task, local=False):
        from huggingface_hub import hf_hub_download
        self.task = task
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        repo,rev = REPOS[task]
        opts = dict(revision=rev,local_files_only=local,trust_remote_code=False)
        if task=='text':
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(repo,**opts)
            self.model = AutoModel.from_pretrained(repo,**opts)
        elif task=='image':
            import timm
            from safetensors.torch import load_file
            from torchvision import transforms as T
            path = Path('data/cache/models--OwensLab--commfor-model-384/blobs/b89f36275f3bf5e2b040eee36597a8f19db051bff9a473a9cf7b2466284fb387')
            if not path.is_file():
                path = hf_hub_download(repo,'model.safetensors',revision=rev,local_files_only=local)
            self.model = timm.create_model('vit_small_patch16_384.augreg_in21k_ft_in1k',pretrained=False,num_classes=1)
            self.model.load_state_dict({k.removeprefix('vit.'):v for k,v in load_file(path).items()})
            self.transform = T.Compose([T.Resize(440),T.CenterCrop(384),T.ToTensor(),
                                       T.Normalize([.485,.456,.406],[.229,.224,.225])])
        elif task=='video':
            import cv2
            from transformers import SiglipVisionModel
            self.model = SiglipVisionModel.from_pretrained(repo,**opts)
            face_path = hf_hub_download('opencv/face_detection_yunet','face_detection_yunet_2023mar.onnx',
                revision='3cc26e7f1014a5ee5d74a42acee58bafc9d0a310',local_files_only=local)
            self.face = cv2.FaceDetectorYN_create(str(face_path),'',(320,320),.8)
        elif task=='audio':
            import onnxruntime as ort
            from transformers import Wav2Vec2Model
            self.model = Wav2Vec2Model.from_pretrained(repo,**opts)
            name,version = REPOS['aasist']
            path = Path('data/cache/models--SpeechAntiSpoofingBenchmarks--W2V2-AASIST/blobs/837169def567cd68d94f7b5a6bd7ef55a7b64ea9cec61364944bcb66521e92d3')
            if not path.is_file():
                path = hf_hub_download(name,'w2v2-aasist.onnx',revision=version,local_files_only=local)
            with open(path,'rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!='837169def567cd68d94f7b5a6bd7ef55a7b64ea9cec61364944bcb66521e92d3':
                    raise ValueError('Speech checkpoint changed')
            options = ort.SessionOptions()
            options.intra_op_num_threads=2
            # Colab may advertise TensorRT without its required shared libraries.
            providers = ['CPUExecutionProvider']
            if self.device == 'cuda' and 'CUDAExecutionProvider' in ort.get_available_providers():
                providers.insert(0, 'CUDAExecutionProvider')
            self.ort = ort.InferenceSession(path, options, providers=providers)
            print('Audio backends:', self.device, self.ort.get_providers())
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, raw):
        if self.task=='text':
            text = raw.decode('utf8')
            if len(text.split())<20:
                raise ValueError('Too few words')
            batch = self.tokenizer(text,return_tensors='pt',max_length=256,truncation=True).to(self.device)
            hidden = self.model(**batch).last_hidden_state.mean(1)[0]
            return hidden.float().cpu(),torch.tensor(style(text),dtype=torch.float32)
        if self.task=='image':
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert('RGB')
                score = self.model(self.transform(rgb)[None].to(self.device)).flatten()
                pixels = np.asarray(rgb.resize((96,96))).copy()
            return score.float().cpu(),torch.from_numpy(pixels).permute(2,0,1).float()/255
        if self.task=='video':
            return self.video(raw)
        from scipy.signal import resample_poly
        import soundfile as sf
        with sf.SoundFile(io.BytesIO(raw)) as audio:
            rate = audio.samplerate
            wave = audio.read(round(rate*4.04),always_2d=True,dtype='float32').mean(1)
        if len(wave)<rate/2 or not np.isfinite(wave).all() or np.std(wave)<1e-6:
            raise ValueError('Insufficient signal')
        wave = np.resize(resample_poly(wave,16000,rate),64600).astype('float32')
        logit = self.ort.run(['logits'],{'wav':wave[None]})[0][0,1]
        norm = (wave-wave.mean())/(wave.std()+1e-7)
        hidden = self.model(torch.from_numpy(norm)[None].to(self.device)).last_hidden_state[0]
        return hidden.float().mean(0).cpu(),torch.tensor([-float(logit)])

    def video(self, raw):
        import cv2
        frames,faces,found = [],[],[]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'clip.mp4'
            path.write_bytes(raw)
            cap = cv2.VideoCapture(str(path))
            try:
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if n<8:
                    raise ValueError('Insufficient frames')
                for pos in np.linspace(0,n-1,8,dtype=int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,int(pos))
                    ok,frame = cap.read()
                    if not ok:
                        raise ValueError('Frame decode failed')
                    frame = cv2.resize(frame,(320,320))
                    _,detections = self.face.detect(frame)
                    boxes = []
                    for detection in detections if detections is not None else ():
                        x,y,w,h = map(int,detection[:4])
                        if x>=0 and y>=0 and x+w<=320 and y+h<=320 and min(w,h)>=16:
                            boxes.append((x,y,w,h))
                    frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                    frames.append(cv2.resize(frame,(224,224)))
                    found.append(bool(len(boxes)))
                    if len(boxes):
                        x,y,w,h = max(boxes,key=lambda b:b[2]*b[3])
                        faces.append(cv2.resize(frame[y:y+h,x:x+w],(224,224)))
            finally:
                cap.release()
        batch = torch.from_numpy(np.stack(frames+faces)).permute(0,3,1,2).float()/127.5-1
        embeddings = torch.cat([self.model(pixel_values=b.to(self.device)).pooler_output.float().cpu()
                                for b in batch.split(4)])
        crops = torch.zeros_like(embeddings[:8])
        if faces:
            crops[torch.tensor(found)] = embeddings[8:]
        return embeddings[:8],torch.cat([crops,torch.tensor(found)[:,None]],dim=1)
