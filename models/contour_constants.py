"""Controlled removal of explicit profile priors, class identity and then frame-relative geometry."""
import numpy as np
from models.contour import features as feat,readout,fusion

ARMS=("constant","anonymous","interior")


def control(g,nc,arm):
    assert arm in ARMS and nc in (6,10)
    h=dict(g)
    assert g["features"].shape[-1]==55+nc and g["sides"].shape[-1]==13
    code=g["features"][...,-nc:]
    assert np.all(code.sum(-1)==1) and np.array_equal(code.argmax(-1),g["cls"])
    if arm!="constant":
        h["features"]=g["features"].copy()
        h["features"][...,-nc:]=0
    if arm=="interior":
        # features[19:27] are the first two pairs of axis statistics (relative
        # dimensions and margins). Sides 0:3 contain log ratio, margin, edge bit.
        for j,k in enumerate((g["size"]/feat.wh4(g["window"]),g["margin"].clip(-.3,.5))):
            z=feat.take_axis(k,g["flip"])
            for a in range(2):
                target=19+j*4+a*2
                assert np.array_equal(g["features"][...,target],.5*(z[...,a]+z[...,a+2]))
                assert np.array_equal(g["features"][...,target+1],np.abs(z[...,a]-z[...,a+2]))
        assert np.array_equal(g["sides"][...,2],feat.take_axis(g["margin"]<=.025,g["flip"]))
        h["features"][...,19:27]=0.
        h["sides"]=g["sides"].copy()
        h["sides"][...,:3]=0.
    h["profiles"]=h["photo"]=np.zeros_like(g["score"])
    return h,np.zeros_like(g["box"]),np.full_like(g["box"],.1)


def infer(obs,arm,trees):
    rows=readout.raw(obs)
    g=feat.batch_features(obs,image=False)
    h,d,s=control(g,obs["scores"].shape[-1],arm)
    return fusion.postprocess(h,d,s,trees,rows,"both",.75)
