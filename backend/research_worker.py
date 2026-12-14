"""Opt-in local comparison of independent detector heads with no verdict authority."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from threading import Lock

LOCK = Lock()
NAMES = {'text':'DeBERTa and style', 'image':'Community Forensics and residual CNN',
         'video':'SigLIP temporal generation', 'audio':'XLS-R and W2V2-AASIST'}
SCOPE = {'text':'First 256 tokens of English prose.', 'image':'Center crop and resized pixel residuals.',
         'video':'Eight sampled frames with optional face crops. This checks full synthesis.',
         'audio':'First speech window, up to 4.04 seconds.'}


@lru_cache(maxsize=1)
def load(folder, task, stamp):
    import torch
    from training.cloud_features import Features, REPOS
    from training.cloud_train import Detector
    report = json.loads((folder/'report.json').read_text())
    if (report['scope'] != 'development regression' or report['task'] != task or
            tuple(report['backbone']) != REPOS[task] or
            (task=='audio' and tuple(report['secondary']) != REPOS['aasist'])):
        raise ValueError('Incompatible research checkpoint')
    path = folder/'head.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=report['head_sha256']:
        raise ValueError('Checkpoint mismatch')
    head = Detector(task,report['primary_width'],report['secondary_width'])
    head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return Features(task,local=True),head.eval(),report


def compare(directory, task, raw):
    row = dict(id='research_'+task,name=NAMES[task],status='unavailable',probability=None,
               verdict='Inconclusive',explanation='Research model unavailable or input unsupported.')
    folder = Path(directory)/task
    try:
        import torch
        with LOCK, torch.no_grad():
            model,head,report = load(folder,task,(folder/'report.json').stat().st_mtime_ns)
            a,b = model(raw)
            z = head(a[None],b[None]).item()*report['slope']+report['intercept']
            if math.isfinite(z):
                row.update(status='analyzed',probability=round(torch.sigmoid(torch.tensor(z)).item(),5),
                           revision=report['head_sha256'],verdict='Experimental score',
                           explanation=SCOPE[task]+' Development comparison only. Independent validation is pending.')
    except Exception as exc:
        # Optional comparisons must never interrupt the primary report.
        import logging
        logging.getLogger('uvicorn.error').warning('research task=%s failed=%s',task,type(exc).__name__)
    return row
