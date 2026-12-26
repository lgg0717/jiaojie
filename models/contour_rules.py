"""Two low-cost frame-extent controls. Fixed before their first validation use."""
import numpy as np
from models.contour.features import apply_rows,wh4,REFINE
from models.contour.tabular import projected


def template(labels,nc):
    count=np.zeros((nc,2),dtype=np.int64)
    wide=np.zeros_like(count)
    for f in labels:
        size=np.asarray(f["size"][::-1])
        for category,_,_,w,h in f["targets"]:
            wh=np.asarray((w,h))
            if wh.max()<4*wh.min(): continue
            a=wh.argmax()
            count[int(category),a]+=1
            wide[int(category),a]+=int(wh[a]>=.95*size[a])
    active=(count>=20)&(5*wide>=4*count)
    return dict(total=count.tolist(),full=wide.tolist(),active=active.tolist())


def extend(rows,window,kind,policy=None):
    """Control output depends only on detector boxes, predicted class and known valid area."""
    assert kind in ("span70","template") and len(rows)==len(window)
    buf=np.zeros((len(rows),REFINE,6),np.float32)
    for i,a in enumerate(rows): buf[i,:min(len(a),REFINE)]=a[:REFINE]
    b=buf[:,:,:4]
    bounds=np.broadcast_to(np.asarray(window,dtype=np.float32)[:,None],b.shape)
    wh=wh4(b)[...,:2]
    area=wh4(bounds)[...,:2]
    if kind=="span70":
        left=(b[...,:2]-bounds[...,:2])/area
        right=(bounds[...,2:]-b[...,2:])/area
        use=(wh>=.70*area)&(left<=1/6)&(right<=1/6)
    else:
        active=np.asarray(policy["active"],bool)
        cls=buf[...,5].astype(int)
        assert (cls>=0).all() and (cls<len(active)).all()
        use=active[cls]&(wh>=3*wh[...,::-1])&(wh>=.5*area)
    use&=buf[...,4:5]>.001
    out=np.where(np.concatenate((use,use),axis=-1),bounds,b)
    out=projected(dict(window=bounds),out)
    return apply_rows(rows,boxes=out),int(use.any(-1).sum())
