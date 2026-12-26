"""A global alert-cost coefficient learned on training candidates. Only relative scores are changed."""
import numpy as np
from . import priority as P

LIMIT=24
def strength(t,k,coefficients,local=True):
    # The prior correction and the visibility check are independent of the order of non-overlapping detections.
    x=t[:LIMIT]
    if not len(x):return np.empty(0,np.float32)
    b=x[:,:4]
    s=x[:,4]
    ratio=P.aspect(b)
    base=P.weight(ratio,k)
    z=base*np.asarray(coefficients,np.float32)[x[:,5].astype(np.int32)]
    if local:
        wh=b[:,2:]-b[:,:2]
        area=wh[:,0]*wh[:,1]
        d=np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2])
        overlap=d.clip(0,None).prod(-1)
        iou=overlap/np.maximum(area[:,None]+area[None]-overlap,1.e-7)
        leader=(iou*s[None]).max(1)
        z*=s/(s+.05)*np.minimum(1.,s/np.maximum(leader,1.e-6))
    return z.astype(np.float32,copy=False)

def change(a,spec,control="full"):
    if not len(a):return a.copy()
    if control not in ("full","uniform","global","single"):raise ValueError(control)
    prior=spec["weights"]
    if control=="uniform":prior=[1.]*len(prior)
    z=strength(a,spec["slope"],prior,local=control!="global")
    x=a.copy()
    gain=spec["gain"] if control!="single" else 1.
    x[:len(z),4]=P.risk(a[:len(z),4],z,1.+gain)
    order=np.argsort(-x[:len(z),4],kind="stable")
    x[:len(z)]=x[order]
    if len(x)>len(z) and x[len(z)-1,4]<x[len(z),4]:
        return x[np.argsort(-x[:,4],kind="stable")]
    return x
