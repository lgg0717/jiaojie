"""Image-supported short-side correction, no learned class prior, voting or extra detector forward."""
import numpy as np
import torch
from .features import REFINE, wh4, SIGN, take_axis, profiles, apply_rows
from .axis import inputs


def geometry(obs):
    b=obs["native"][:,:REFINE,:4]
    s=obs["native"][:,:REFINE,4]
    wh=wh4(b)
    flip=wh[...,0]>wh[...,1]
    return dict(box=b,size=wh,flip=flip,score=s,window=np.broadcast_to(obs["window"][:,None].astype(np.float32),b.shape))


@torch.inference_mode()
def evidence(obs,model,kind="aligned"):
    assert kind in ("aligned","transposed","blind")
    g=geometry(obs)
    result=np.zeros_like(g["box"])
    scale=np.zeros_like(result)
    take=g["score"]>=.01
    if take.any():
        p=profiles(obs,g)[0][take]
        if kind=="transposed":p=p[:,::-1]
        if kind=="blind":p=np.zeros_like(p)
        a=inputs(*(torch.from_numpy(np.array(x,copy=True)) for x in (p,g["box"][take],g["window"][take],g["flip"][take])))
        d,sigma=model(*a)
        result[take]=take_axis(d.numpy(),g["flip"][take])
        scale[take]=take_axis(sigma.numpy(),g["flip"][take])
    return g,result,scale


def readout(g,d,sigma,rows,mode="short",quality="survival"):
    """The magnitude of correction vanishes continuously at the square boundary."""
    assert mode in ("short","long","both","none") and quality in ("survival","geometric","none")
    wh=g["size"]
    alpha=1.-wh.min(-1,keepdims=True)/wh.max(-1,keepdims=True)
    use=g["score"]>=.01
    weight=(alpha*use[...,None])
    if mode=="short":
        weight=weight*(wh==wh.min(-1,keepdims=True))
    elif mode=="long":
        weight=weight*(wh==wh.max(-1,keepdims=True))
    elif mode=="none":
        weight=np.zeros_like(wh)
    # Movement is bounded by the visible region on the affected axis. Untouched coordinates stay exact.
    proposal=g["box"]+d*SIGN*wh
    bounds=g["window"]
    inward=(proposal-bounds)*SIGN
    safe=proposal+np.maximum(-inward,0.)*SIGN
    safe=np.where(np.all(safe[...,2:]>safe[...,:2]+1.,axis=-1,keepdims=True),safe,g["box"])
    box=g["box"]+weight*(safe-g["box"])
    conf=g["score"]
    if quality=="none":
        return apply_rows(rows,boxes=box)
    # For small side errors, the first-order IoU loss is the sum of the relative absolute errors.
    # Use a smooth bounded overlap proxy; the score is a ranking signal, not a calibrated probability.
    h=np.exp(-np.sum(sigma,axis=-1))
    if quality=="survival":
        h=np.clip((h-.475)/.50,.05,1.)
    # Transition to the unchanged detector tail smoothly.
    ramp=np.clip((conf-.01)/.04,0.,1.)
    scores=conf*(1.-ramp*(1.-h))
    return apply_rows(rows,box,scores)


def predict(obs,model,kind="aligned",mode="short",quality="survival"):
    g,d,s=evidence(obs,model,kind)
    rows=[r[:n] for r,n in zip(obs["native"],obs["count"],strict=True)]
    return readout(g,d,s,rows,mode,quality)
