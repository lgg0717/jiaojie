"""Label construction uses only train annotations and proposals with no source overlap."""
from scripts.steel_v2 import common as C
from models.steel_v3 import parity as M
from scripts.contour_nested import layout as L
from scripts.crossfit import capture as N
from pathlib import Path
import torch,numpy as np,hashlib
ROOT=C.ROOT
RUN=C.R/"steel_v3/parity"
OUT=C.ROOT/"reports/steel_v3/parity"
LOCK=OUT/"train_lock.json"
DOC=OUT/"预设.md"
SEED=122424
SYN=6

def table(ds):
    if ds=="neu":return L.table(ds),None
    from scripts.contour_gc import partition as P
    return P.table(True),P.training_pixels()
def pixels(ds,ns,tab,images):
    if ds=="neu":return N.pixels(ns)
    from scripts.contour_gc.candidates import train_image
    return train_image(images,[tab[n]["index"] for n in ns])
def obs(ds,k,j):
    assert j!=k
    mode="student" if k is None else "inner"
    src=None if k is None else 3-k-j
    names,o,path=C.training_obs(ds,j,mode,"original",keys=("count","native","boxes","scores","window"),inner=src)
    h=j if src is None else src
    folder=C.R/f"nested_{ds}_{mode}{h}"
    membership=L.split(ds,mode,h)
    assert C.load(folder/"membership.json")==membership
    assert C.sha(folder/"weights/last.pt")==C.load(path.parent/"receipt.json")["model"]
    used=set(membership["train"])
    assert not used.intersection(names)
    if k is not None: assert not used.intersection(L.split(ds,"student",k)["held"])
    return names,o,path

def items(ann,o,i,rng):
    gt=np.asarray(ann["truth"],np.float32).reshape(-1,4)
    if not len(gt): return None
    cls=np.asarray(ann["targets"])[:,0]
    # Six simulated windows per truth, with the same noise law on each spatial coordinate.
    target=np.repeat(gt,SYN,axis=0)
    wh=target[:,2:]-target[:,:2]
    delta=rng.normal(0,.105,target.shape).clip(-.21,.21)
    fake=target+np.column_stack([wh,wh])*delta
    fake_score=rng.uniform(.18,.95,(len(fake),1))
    # Held-out raw anchors and representatives from the unmodified NMS.
    j=np.r_[0:24,128:128+min(10,o["count"][i])]
    score=o["scores"][i,j];boxes=o["boxes"][i,j]
    ov=C.iou(gt,boxes)*(cls[:,None]==score.argmax(-1)[None,:])
    valid=(ov.max(0)>=.45)&(score.max(-1)>=.005)
    assign=ov.argmax(0)[valid]
    weight=np.where(j[valid]<128,1.,4.)
    normal=np.bincount(assign,weights=weight,minlength=len(gt))
    real_weight=8.*weight/normal[assign]
    w=np.r_[np.ones(len(fake)),real_weight]
    box=np.vstack((fake,boxes[valid])).astype(np.float32)
    truth=np.vstack((target,gt[assign])).astype(np.float32)
    prob=np.vstack((fake_score,score[valid].max(-1,keepdims=True)))
    size=box[:,2:]-box[:,:2];span=truth[:,2:]-truth[:,:2]
    assert (size>0).all() and (span>0).all()
    y=np.stack((((truth[:,2:]+truth[:,:2])-(box[:,2:]+box[:,:2]))/(2*size),np.log(span/size)),axis=-1)
    return np.column_stack((box,prob,y.reshape(-1,4),w,np.arange(len(w))>=len(fake))).astype(np.float32)

def membership(ds,k):
    assert ds in C.NAMES and k in (None,0,1,2)
    t=L.table(ds)
    ns=sorted(n for n,v in t.items() if v["fold"]!=k)
    hidden=set(t)-set(ns)
    for key in (("cluster","pixels") if ds=="neu" else ("coil","pixels","resized")):
        assert {t[n][key] for n in ns}.isdisjoint({t[n][key] for n in hidden})
    return ns

@torch.no_grad()
def cache(ds,k):
    tab,images=table(ds)
    sec=M.Interval(C.WINDOW[ds],C.SHAPE[ds]).cuda().eval()
    parts=[];deps=[];seen=[]
    digest=hashlib.sha256()
    for j in range(3):
        if j==k:continue
        ns,o,p=obs(ds,k,j)
        deps.extend([p,p.parent/"receipt.json"])
        labels=C.labels(ds,ns);seen+=ns
        rng=np.random.default_rng(SEED+j)
        for b in range(0,len(ns),16):
            sample=ns[b:b+16]
            x=pixels(ds,sample,tab,images)
            rows=[]
            for i in range(b,b+len(sample)):
                a=items(labels[i],o,i,rng)
                if a is None:a=np.empty((0,11),dtype=np.float32)
                rows.append(a)
                digest.update(ns[i].encode());digest.update(a.tobytes())
            n=max(map(len,rows))
            if n==0:continue
            batch=np.zeros((len(sample),n,11),np.float32)
            for t,r in enumerate(rows):batch[t,:len(r),:]=r
            q=torch.as_tensor(batch,device="cuda")
            box,prob=q[...,:4],q[...,4:5]
            feats=sec.features(x,box,prob)
            keep=q[...,9]>0
            parts.append(tuple(a[keep] for a in (*feats,q[...,5:9].unflatten(-1,(2,2)),q[...,9:10],q[...,10:])))
    assert sorted(seen)==membership(ds,k)
    arrays=tuple(torch.cat(a).contiguous() for a in zip(*parts,strict=True))
    assert all(q.isfinite().all() for q in arrays)
    info=dict(images=len(seen),signature=digest.hexdigest(),files=C.hashes(deps),count=len(arrays[-1]),
         real=int(arrays[-1].sum()),synthetic=int((1-arrays[-1]).sum()),device=torch.cuda.get_device_name(),
         parts=[list(v.shape) for v in arrays])
    assert info["synthetic"]%SYN==0
    print(C.stamp(),ds,k,info["images"],"train patches",info["count"],info["real"],flush=True)
    return arrays,info
