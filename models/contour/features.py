"""Order-free local geometry and axis-aligned image measurements for a single NMS pass."""
import numpy as np
import cv2
from .evidence import POOL, REFINE

SIGN = np.asarray([1,1,-1,-1], np.float32)


def wh4(box):
    s = np.maximum(box[...,2:] - box[...,:2],1e-3)
    return np.concatenate((s,s),-1)


def pairwise(a,b):
    tl = np.maximum(a[:,:,None,:2],b[:,None,:,:2])
    br = np.minimum(a[:,:,None,2:],b[:,None,:,2:])
    inter = np.prod(np.maximum(br-tl,0.),-1)
    areas = np.prod(a[...,2:]-a[...,:2],-1)[:,:,None]+np.prod(b[...,2:]-b[...,:2],-1)[:,None,:]
    return inter/np.maximum(areas-inter,1e-6)


def take_axis(x, flip):
    """Canonicalize to short-near, long-near, short-far, long-far."""
    return np.where(flip[...,None],x[...,[1,0,3,2]],x)


def combine(v):
    return np.stack(v,axis=-1).astype(np.float32,copy=False)


def describe(obs):
    """Fixed number of top candidates. Padded rows have score zero and are never returned."""
    post = obs["native"][:,:REFINE]
    B, K = post.shape[:2]
    box,score,cls = post[:,:,:4],post[:,:,4],post[:,:,5].astype(int)
    bounds = obs["window"][:,None].astype(np.float32)
    size = wh4(box)
    size = np.where(score[...,None]>0,size,16.)
    ratio = size/wh4(bounds)
    flip = size[...,0] > size[...,1]
    ar = size[...,:2].max(-1)/size[...,:2].min(-1)
    margin = (box-bounds)*SIGN/size
    # Only same-class support contributes to the continuous within-cluster vote.
    pool = obs["boxes"][:,:POOL]
    pp = obs["scores"][:,:POOL]
    pc = pp.transpose(0,2,1)[np.arange(B)[:,None],cls]
    ov = pairwise(box,pool)
    w = (np.maximum(ov-.45,0)*pc)**2
    mass = w.sum(2,keepdims=True)
    w = w/np.maximum(mass,1e-12)
    vote = np.where(mass>1e-12,w@pool,box)
    diff = (pool[:,None]-vote[:,:,None])/size[:,:,None]
    disp = np.sqrt((w[...,None]*diff**2).sum(2))
    shift = (vote-box)*SIGN/size
    neff = 1/np.maximum((w*w).sum(2),1/POOL)
    overlap = pairwise(box,box)
    same = (cls[:,:,None]==cls[:,None,:])
    higher = np.tril(np.ones((K,K),bool),-1)[None]
    conflict = np.max(overlap*higher*same,-1)
    competitor = np.max(overlap*higher*(~same)*score[:,None,:],-1)
    # A single defect image can contain multiple proposals. These summaries are not class labels.
    conf_cls = (score[:,None,:]*same).max(-1)
    conf_rest = (score[:,None,:]*(~same)).max(-1)
    peak = pp.max(1)
    global_claim = peak[np.arange(B)[:,None],cls]
    logits = obs["scores"][:,POOL:]
    rivals = logits * (np.arange(pp.shape[-1])[None,None,:] != cls[...,None])
    # Distribution spread in feature cells and relative to each decoded side length.
    p = obs["dfl"][:,POOL:]
    g = np.arange(16,dtype=np.float32)
    d = p@g
    var = (p*(g-d[...,None])**2).sum(-1)
    spread = np.sqrt(np.maximum(var,0))
    tail = p[...,0]+p[...,-1]
    entropy = -(p*np.log(np.maximum(p,1e-9))).sum(-1)
    stride = obs["stride"][:,POOL:].astype(np.float32)
    relative = spread*stride[...,None]/size
    # Symmetry under reversal of either axis. Opposing side information remains distinct for correction.
    geom = [score,np.log(np.maximum(score,1e-6)),
            np.log(np.maximum(1.-score,1e-6)),np.log(ar),np.log(stride/8.),
            np.log(1.+neff),np.log(1.+mass[...,0]),conflict,competitor,conf_cls,conf_rest,
            global_claim,rivals.max(-1),conf_cls-score,conf_cls-conf_rest,(w*ov).sum(-1),
            (pc*ov).max(-1), (pc*(ov>.5)).sum(-1), (pc*(ov>.7)).sum(-1)]
    for a in (ratio,margin.clip(-.3,.5),disp,shift,relative,spread,entropy,tail,p.max(-1)):
        c = take_axis(a,flip)
        for j in (0,1):
            geom.extend(((c[...,j]+c[...,j+2])*.5, np.abs(c[...,j]-c[...,j+2])))
    class_feat = [(cls==i).astype(np.float32) for i in range(pp.shape[-1])]
    q = combine(geom+class_feat)
    side = combine([take_axis(a,flip) for a in (
        np.log(ratio),margin.clip(-1.,1.),(margin<=.025),shift,disp,relative,spread,
        entropy,tail,p.max(-1),d/15, p[...,-1],p[...,0])])
    return dict(box=box,score=score,cls=cls,flip=flip,ar=ar,size=size,margin=margin,vote=vote,
                window=np.broadcast_to(bounds,box.shape),
                disp=disp,conflict=conflict,relative=relative,features=q,sides=side)


def patches(obs, box, flip, shape=(37,37), span=(1.8,1.5)):
    """Rectify proposals with short axis on x. Sample image and in-frame support separately."""
    B,K = box.shape[:2]
    h,w = shape
    s = np.linspace(-span[0]/2,span[0]/2,w,dtype=np.float32)
    l = np.linspace(-span[1]/2,span[1]/2,h,dtype=np.float32)
    a = np.stack(np.meshgrid(s,l),-1)
    frac = np.where(flip[...,None,None,None],a[...,::-1],a)+.5
    window = obs["window"][:,None].astype(np.float32)
    xy = box[:,:,None,None,:2]+frac*(box[...,2:]-box[...,:2])[:,:,None,None]
    uv = (xy-window[:,:,None,None,:2])/wh4(window)[:,:,None,None,:2]
    valid = ((uv>=0)&(uv<=1)).all(-1)
    coords = uv*200.-.5
    out = np.empty((B,K,h,w),np.float32)
    for i in range(B):
        out[i] = cv2.remap(obs["image"][i].astype(np.float32),coords[i].reshape(K*h,w,2),None,
                           interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(K,h,w)
    return out,valid


def profiles(obs, geo):
    """Short and long evidence in a predicted coordinate frame. No label-dependent orientation."""
    z, mask = patches(obs,geo["box"],geo["flip"])
    m = mask.astype(np.float32)
    norm = np.maximum(m.sum((-2,-1),keepdims=True),1.)
    mu = (z*m).sum((-2,-1),keepdims=True)/norm
    std = np.sqrt(((z-mu)**2*m).sum((-2,-1),keepdims=True)/norm+4.)
    r = np.clip((z-mu)/std,-4.,4.)
    # Suppress nearly linear background gradients by interpolating between flanks.
    a = r[...,:4].mean(-1,keepdims=True)
    b = r[...,-4:].mean(-1,keepdims=True)
    t = np.linspace(0.,1.,37,dtype=np.float32)
    local = r-(1-t)*a-t*b
    grad = np.abs(np.gradient(r,axis=-1))
    def pool(ax):
        region = (slice(6,31),slice(None)) if ax==0 else (slice(None),slice(8,29))
        def reduce(y, op=np.mean):
            return op(y[(...,*region)], axis=ax-2)
        c = [reduce(r),reduce(r,np.std),reduce(local),reduce(np.abs(local)),reduce(grad),
             reduce(grad,np.max),reduce(m),reduce(np.abs(local),np.max)]
        return combine(c)
    # B,K,2,37,8. Signal at each coordinate aggregates samples across the other dimension.
    prof = np.stack((pool(0),pool(1)),2)
    inner = prof[:,:,:,12:25]
    stats = [std[...,0,0],mu[...,0,0]]
    for j,k in enumerate((8,6)):
        f = prof[:,:,j]
        for ch in (1,3,4,7):
            central = inner[:,:,j,:,ch]
            side = np.concatenate((f[:,:,:k,ch],f[:,:,-k:,ch]),2)
            stats.extend([central.mean(2),central.max(2),central.std(2),side.mean(2),
                          central.mean(2)-side.mean(2),central.max(2)-side.max(2)])
    return prof,combine(stats)


def batch_features(obs, image=True, batch=24):
    chunks = []
    for i in range(0,len(obs["count"]),batch):
        sub = {k:v[i:i+batch] for k,v in obs.items()}
        geom = describe(sub)
        if image:
            geom["profiles"],geom["photo"] = profiles(sub,geom)
        assert all(np.isfinite(v).all() for v in geom.values())
        chunks.append(geom)
    return {k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]}


def apply_rows(native, boxes=None, scores=None):
    """Keep every native detection unless below the common confidence threshold after calibration."""
    result = []
    for i,x in enumerate(native):
        rows = x.copy()
        k = min(REFINE,len(x))
        if boxes is not None:
            rows[:k,:4] = boxes[i,:k]
        if scores is not None:
            rows[:k,4] = scores[i,:k]
            rows = rows[rows[:,4]>.001]
            rows = rows[np.argsort(-rows[:,4],kind="stable")]
        result.append(rows)
    return result
