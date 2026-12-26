"""Training-only strip supervision for the development study."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from scripts.steel_v3 import pair_data as B
from scripts.steel_v2 import common as C
from models.steel_v3 import gain as M
from scripts.metrics import groups
from pathlib import Path
import torch, numpy as np,hashlib

ROOT=C.ROOT
RUN=C.R/"steel_v3/gain"
OUT=ROOT/"reports/steel_v3/gain"
LOCK=OUT/"train_lock.json"
SYN=4
SEED=312004

def targets(geo,gt):
    """v is signed overlap surplus, d is the non-intersecting fraction times B/U.
    The second-to-last axis holds the two outward-facing sides of the shorter dimension.
    """
    lo,hi,swap,wh,*_=geo
    rel0=(gt[...,:2]-lo)/(hi-lo)
    rel1=(gt[...,2:]-lo)/(hi-lo)
    lower=torch.where(swap,rel0.flip(-1),rel0)
    upper=torch.where(swap,rel1.flip(-1),rel1)
    area=(upper-lower)
    avail=(upper.clamp_max(1)-lower.clamp_min(0)).relu()
    intersection=avail[...,0:1]*avail[...,1:]
    union=1+area[...,0:1]*area[...,1:]-intersection
    j=intersection/union
    # Relative coordinate in the outward direction, origin at each old edge.
    begin=torch.cat((-upper[...,:1],lower[...,:1]-1),-1).unsqueeze(-1)
    end=torch.cat((-lower[...,:1],upper[...,:1]-1),-1).unsqueeze(-1)
    r=torch.arange(-5,5,device=gt.device,dtype=gt.dtype)*M.STEP
    h=(((r+M.STEP).minimum(end)-r.maximum(begin)).relu()/M.STEP)*avail[...,None,1:]
    v=((1+j[...,None])*h-j[...,None])/union[...,None]
    d=(1-h)/union[...,None]
    # Equally sized direct and absolute-quality controls.
    move=torch.linspace(-.20,.20,21,device=gt.device,dtype=gt.dtype)
    def integral(x):
        return (x.minimum(end)-begin).relu()*avail[...,None,1:]
    delta=integral(move)-integral(torch.zeros_like(move))
    iq=(intersection[...,None]+delta)/(union[...,None]+move-delta)
    position=end.clamp(-.2,.2)
    dis=(1-(position-move).abs()/.02).relu()
    dis=dis/dis.sum(-1,keepdim=True)
    return torch.cat((v,d,j[...,None].expand_as(end)),-1),iq,dis,j

def loss(kind,logits,z,iq,dis,target,weights):
    # Mixed shape of training data: real candidate quality and foreground-only movement supervision.
    a=logits[...,:21]
    if kind=="direct":
        reg=-(a.log_softmax(-1)*dis).sum(-1).mean(-1)
    elif kind=="absolute":
        reg=(a.sigmoid()-iq).square().mean((-1,-2))*32
    else:
        reg=(a[...,:10].tanh()-z[...,:10]).square().mean((-1,-2))
        reg=reg+(a[...,10:].sigmoid()-z[...,10:]).square().mean((-1,-2))
    q=torch.nn.functional.binary_cross_entropy_with_logits(logits[...,21:].mean(-2),target,reduction="none")
    raw=torch.stack((reg,.45*q[...,0],.25*q[...,1]),-1)
    return (raw*weights).mean(0).sum()

def items(ann,o,i,rng,w):
    gt=np.asarray(ann["truth"],np.float32).reshape(-1,4)
    cls=np.asarray(ann["targets"]).reshape(-1,5)[:,0].astype(int)
    thin=groups(ann)["slender"]
    target=np.repeat(gt,SYN,axis=0)
    span=target[:,2:]-target[:,:2]
    # Four perturbed boxes per training annotation. Never supervise real hit rate on perturbations.
    delta=rng.normal(0,.09,target.shape).clip(-.20,.20)
    fake=target+np.column_stack([span,span])*delta
    fake_p=rng.uniform(.16,.90,(len(fake),1))
    box=o["boxes"][i,:M.K];score=o["scores"][i,:M.K]
    p=score.max(-1)
    cut=np.clip(box,np.tile(w[:2],2),np.tile(w[2:],2))
    keep=(p>.003)&((cut[:,2:]-cut[:,:2]).min(-1)>1.)
    cut=cut[keep];c=score.argmax(-1)[keep];p=p[keep]
    if len(gt):
        ov=C.iou(gt,cut)*(cls[:,None]==c[None,:])
        idx=ov.argmax(0)
        good=ov.max(0)>=.30
        best=ov.max(0);aligned=gt[idx];group=thin[idx]
        freq=np.bincount(idx[good],minlength=len(gt))[idx].clip(1,None)
    else:
        good=best=group=np.zeros(len(p));aligned=cut.copy();freq=np.ones(len(p))
    # Quality is per anchor, not a post-suppression guarantee of a distinct match.
    levels=np.linspace(.50,.95,10,dtype=np.float32)
    real_q=.35*(best>=.50)+.65*(best[:,None]>=levels).mean(1)
    w_real=np.column_stack((8.*good/freq,np.ones_like(p),good))
    w_syn=np.tile([1.,0.,0.],(len(fake),1))
    return np.column_stack((np.vstack((fake,cut)),np.vstack((fake_p,p[:,None])),
        np.vstack((target,aligned)),np.vstack((np.zeros((len(fake),2)),np.column_stack((real_q,group)))),
        np.vstack((w_syn,w_real)),np.arange(len(fake)+len(p))>=len(fake))).astype(np.float32)

@torch.no_grad()
def cache(ds,k,quick=False):
    tab,images=B.table(ds)
    head=M.Gain(C.WINDOW[ds],C.SHAPE[ds]).cuda().eval()
    other=M.Gain(C.WINDOW[ds],C.SHAPE[ds],"exchange").cuda().eval()
    parts=[];deps=[];seen=[];digest=hashlib.sha256()
    for j in range(3):
        if j==k:continue
        ns,o,p=B.obs(ds,k,j)
        deps.extend([p,p.parent/"receipt.json"])
        if quick:ns=ns[:16]
        labels=C.labels(ds,ns);seen+=ns
        rng=np.random.default_rng(SEED+j)
        for b in range(0,len(ns),16):
            sample=ns[b:b+16]
            x=B.pixels(ds,sample,tab,images)
            rows=[]
            for i in range(b,b+len(sample)):
                a=items(labels[i],o,i,rng,np.asarray(C.WINDOW[ds]))
                rows.append(a);digest.update(ns[i].encode());digest.update(a.tobytes())
            n=max(map(len,rows))
            if n==0:continue
            batch=np.zeros((len(sample),n,15),np.float32)
            for t,r in enumerate(rows):batch[t,:len(r)]=r
            q=torch.as_tensor(batch,device="cuda")
            geo=head.geometry(q[...,:4]);score=q[...,4:5]
            x1=head.features(x,geo,score);x2=other.features(x,geo,score)
            z,iq,dis,j0=targets(geo,q[...,5:9])
            keep=geo[-1].squeeze(-1)&(q[...,11:14].sum(-1)>0)
            parts.append(tuple(a[keep] for a in (x1,x2,z,iq,dis,q[...,9:11],q[...,11:14],q[...,14])))
            if quick:break
        if quick:break
    if not quick:assert sorted(seen)==B.membership(ds,k)
    values=tuple(torch.cat(a).contiguous() for a in zip(*parts,strict=True))
    assert all(q.isfinite().all() for q in values)
    a,b,z,iq,dis,target,w,real=values
    w=w/w.mean(0).clamp_min(1.e-6)
    info=dict(images=len(seen),signature=digest.hexdigest(),files=C.hashes(deps),count=len(a),
        real=int(real.sum()),synthetic=int((1-real).sum()),actual_positive=int(((real>0)&(w[:,0]>0)).sum()),
        device=torch.cuda.get_device_name(),parts=[list(v.shape) for v in values])
    print(C.stamp(),ds,k,info["images"],"train boxes",len(a),info["real"],info["actual_positive"],flush=True)
    return (a,b,z,iq,dis,target,w),info

def batches(data,kind):
    a,b,*rest=data
    if kind=="exchange":a=b
    if kind=="blind":
        a=a.clone()
        a[...,:8*M.N]=0.;a[...,-1]=0.
    return (a,*rest)
