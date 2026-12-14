"""One-time migration of the pinned V3 linear head to version-independent arrays."""
from io import BytesIO
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
from scipy.special import expit
import joblib
from evaluation.image_v5 import BASE


def main():
    blob=(BASE/'image-v3/47c17fba20c3/ClaimVen-Image-V3.zip').read_bytes()
    if sha256(blob).hexdigest()!='515bcff08889dabfd400163e4eb1940533848cfa58d172dacc8d4c0b635c6fbf':
        raise ValueError('Unexpected V3 archive')
    with ZipFile(BytesIO(blob)) as z:
        head,cal=joblib.load(BytesIO(z.read('fusion.joblib')))
    scaler,linear=head.steps[0][1],head.steps[1][1]
    weights=linear.coef_[0]/scaler.scale_
    bias=linear.intercept_[0]-scaler.mean_@weights
    w=weights*cal.coef_[0,0]
    b=bias*cal.coef_[0,0]+cal.intercept_[0]
    x=np.random.default_rng(321).normal(size=(1024,len(w)))*scaler.scale_+scaler.mean_
    np.testing.assert_allclose(expit(x@w+b),cal.predict_proba(head.decision_function(x)[:,None])[:,1],atol=1e-10,rtol=1e-10)
    path=BASE/'image-v53/v3-linear.npz'
    np.savez(path,w=w,b=b)
    print(sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
