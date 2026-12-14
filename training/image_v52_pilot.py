"""Rebuild the specialist from local V4 shard zero and replay the 280 pilot cases."""
import json
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256

import numpy as np

from training.image_v52 import collect, specialist_data, train
from training.make_image_v52 import OUT


def main():
    folder=OUT/'image-v4'
    out=OUT/'image-v52'
    out.mkdir(exist_ok=True)
    if sha256((folder/'first.zip').read_bytes()).hexdigest()!='46f6b02294769d57d0a81dc84e44c19a5a4da7df287ef4c6c10d70920ab3bc74':
        raise ValueError('Expected original V4 shard zero')
    jobs=json.loads((OUT/'image-v51/pilot-plan.json').read_text())
    rows=[json.loads((OUT/'image-v51/pilot'/(r['key']+'.json')).read_text()) for r in jobs]
    if any(row[k]!=v for job,row in zip(jobs,rows,strict=True) for k,v in job.items()):
        raise ValueError('Pilot checkpoint mismatch')
    x=collect(rows,folder,out/'cache')
    excluded={r['key'] for r in rows}
    excluded.update(r[0] for r in json.loads((OUT/'image-v3-manifest.json').read_text()))
    with ZipFile(Path.home()/'Downloads/ClaimVen-Image-V51.zip') as z:
        excluded.update(r['key'] for r in json.loads(z.read('scores.json')))
    a,b,keys=specialist_data(folder/'first.zip',json.loads((folder/'first.json').read_text()),excluded)
    np.savez_compressed(out/'pilot.npz',a=a,b=b,keys=keys,x=x)
    train(rows,x,a,b,keys,out)


if __name__=='__main__':
    main()
