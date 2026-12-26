"""A compact four-side readout conditioned on agreement between the detector and image measurements."""
import numpy as np
from . import tabular as tab, forest
from .features import take_axis, SIGN, apply_rows


def derived(geo, delta, sigma, select):
    flip = geo["flip"][select]
    residual = take_axis(delta[select],flip)
    unc = take_axis(sigma[select],flip)
    dispersion = take_axis(geo["disp"][select],flip)
    spread = take_axis(geo["relative"][select],flip)
    consistency = np.abs(residual)/np.sqrt(unc**2+dispersion**2+.0001)
    prior = np.stack((residual, unc, consistency,
                      residual/(1.+(unc/.08)**2),unc/(spread+.01)),-1)
    a = np.stack([residual[:,:2]+residual[:,2:],np.abs(residual[:,:2]-residual[:,2:]),
                  unc[:,:2]+unc[:,2:],np.abs(unc[:,:2]-unc[:,2:]),
                  consistency[:,:2]+consistency[:,2:],unc[:,:2]*unc[:,2:]],axis=2)
    return prior.astype(np.float32),a.reshape(len(residual),12).astype(np.float32)


def side_matrix(geo,d,s,mask):
    z = tab.choose(geo,mask)
    base = tab.side_features(z,photo=False)
    a,b = derived(geo,d,s,mask)
    orient = np.concatenate((a,a[:,[2,3,0,1]],np.broadcast_to(b[:,None],(len(a),4,12))),-1)
    return np.concatenate((base,orient.reshape(len(a)*4,-1)),axis=-1)


def quality_matrix(geo,d,s,mask,shift):
    base = tab.score_features(tab.choose(geo,mask),photo=False)
    a,b = derived(geo,d,s,mask)
    z = take_axis(shift[mask],geo["flip"][mask])
    gap = np.abs(z-a[:,:,0])
    geom = [b,z[:,:2]+z[:,2:],np.abs(z[:,:2]-z[:,2:]),
            gap[:,:2]+gap[:,2:], np.maximum(a[:,:2,2],a[:,2:,2])]
    return np.concatenate((base,*geom),axis=-1).astype(np.float32)


def residual(geo,d,s,model):
    mask = geo["score"]>=.01
    correction = np.zeros_like(geo["box"])
    if mask.any():
        z = side_matrix(geo,d,s,mask)
        r = forest.predict(model,z).reshape(-1,4)
        correction[mask] = take_axis(np.clip(r,-.15,.15),geo["flip"][mask])
    return correction


def confidence(geo,d,s,shift,model):
    q = geo["score"].copy()
    mask = geo["score"]>=.01
    if mask.any():
        z = quality_matrix(geo,d,s,mask,shift)
        q[mask] = forest.predict(model,z).clip(.002,.999)
    return q


def postprocess(geo,d,s,packed,rows,stage="both",weight=.5):
    delta=residual(geo,d,s,forest.read(packed,"box"))
    box=tab.adjust(geo,delta)
    q=confidence(geo,d,s,delta,forest.read(packed,"score"))
    assert stage in ("both","box","score")
    return apply_rows(rows,boxes=None if stage=="score" else box,
                      scores=None if stage=="box" else tab.blend(geo,q,weight))
