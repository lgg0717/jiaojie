"""Inspect native four-side distributions on the already fixed training frames. No parameter changes."""
import argparse,json
from pathlib import Path
import numpy as np
from scripts.phase.gate import ROOT,RUNS,SEEDS,DATA,read_json,digest,now,verify_data
from scripts.phase.probe import LOCK as IMAGES
from scripts.edge_init import torch,cv2,pretrained,source_id
from scripts.subspace.sample import read_images,xywh2xyxy

REPORT=ROOT/"reports/dispersion"
OUT=RUNS/"dispersion"
CACHE=OUT/"inspection"
LOCK=REPORT/"inspection_lock.json"
FILES=("reports/dispersion/离散回归检查预设.md","scripts/dispersion/__init__.py",
       "scripts/dispersion/observe.py","scripts/dispersion/analysis.py",
       "reports/phase/probe_lock.json","reports/phase/study_lock.json","models/regression.py",
       "scripts/subspace/sample.py","scripts/edge_init.py")


def signature():
    models={}
    for ds in DATA:
        for s in SEEDS:
            name=f"{ds}_fullspan_s{s}"
            r=read_json(RUNS/name/"record.json")
            path=RUNS/name/"weights/last.pt"
            assert digest(path)==r["last_sha256"] and r["epochs"]==100 and r["status"]=="completed"
            models[name]=r["last_sha256"]
    return dict(models=models,files={f:digest(ROOT/f) for f in FILES},device="cpu",batch=1,side=640,
                seed=20261218,draws=5000,limit=10,conf=.001,min_iou=.5,development_only=True)


def freeze():
    assert not LOCK.exists() and not CACHE.exists()
    for ds in DATA:
        verify_data(ds)
    s=signature()
    with LOCK.open("x",encoding="utf-8") as f:
        json.dump(dict(created=now(),plan=s),f,indent=2,ensure_ascii=False,allow_nan=False)
    print("Signed",digest(LOCK),flush=True)


def ious(gt,p):
    inter=(np.minimum(gt[:,None,2:],p[None,:,2:])-np.maximum(gt[:,None,:2],p[None,:,:2])).clip(min=0).prod(-1)
    area=lambda b:(b[:,2:]-b[:,:2]).clip(min=0).prod(-1)
    return inter/(area(gt)[:,None]+area(p)[None,:]-inter).clip(min=1.e-9)


def proposals(ds,seed):
    return CACHE/f"{ds}_fullspan_s{seed}.npz"


def readout(indices,logits):
    # Independent binary64 from raw logits to positions. No tensors or installed DFL projection.
    steps=np.where(indices<6400,8,np.where(indices<8000,16,32))
    local=indices-np.where(indices<6400,0,np.where(indices<8000,6400,8000))
    xy=np.stack((local%(640//steps),local//(640//steps)),axis=1)+.5
    t=logits.reshape(-1,4,16).astype(np.float64)
    p=np.exp(t-t.max(-1,keepdims=True))
    p/=p.sum(-1,keepdims=True)
    mu=p@np.arange(16.)
    spans=mu[:,:2]+mu[:,2:]
    limit=np.maximum(15.,4*spans[:,::-1])
    factor=1+2*np.maximum(spans-limit,0)/np.maximum(spans,1)*(steps==16)[:,None]
    d=mu*np.tile(factor,(1,2))
    xyxy=np.concatenate((xy-d[:,:2],xy+d[:,2:]),1)*steps[:,None]
    return p,mu,xyxy,steps


def check(rec,labels,gt,cell,prob,logit,boxes,true_iou):
    assert len(rec)==len(gt) and len(set(rec[:,0]))>0
    assert len(labels)==len(cell)==len(logit)==len(prob)==len(boxes)==len(true_iou)
    assert np.all(np.isfinite(logit)) and prob.min()>=.001 and prob.max()<=1
    assert (labels>=0).all() and (labels<len(gt)).all() and ((cell>=0)&(cell<8400)).all()
    assert np.bincount(labels).max()<=10 and true_iou.min()>=.5
    assert len(set(zip(rec[labels,0],cell)))==len(labels)
    p,mu,decoded,steps=readout(cell,logit)
    gap=np.max(np.abs(decoded-boxes))
    assert gap<.003,gap
    truth=gt[labels].astype(float)
    b=boxes.astype(float)
    area=lambda z:(z[:,2:]-z[:,:2]).prod(-1)
    t=(np.minimum(truth[:,2:],b[:,2:])-np.maximum(truth[:,:2],b[:,:2])).clip(min=0).prod(-1)
    iou=t/(area(truth)+area(b)-t)
    assert np.max(abs(iou-true_iou))<1.e-5
    return float(gap)


@torch.inference_mode()
def measure(ds,s):
    name=f"{ds}_fullspan_s{s}"
    path=proposals(ds,s)
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert str(z["lock"])==digest(LOCK)
        return
    files=read_json(IMAGES)["plan"]["images"][ds]
    paths=[(ROOT/"data"/ds/"images/train"/n,None,source_id(ds,n)) for n in files]
    net,ckpt=pretrained(ds,s,"fullspan",torch.device("cpu"))
    assert not net.training and not net.is_fused()
    assert digest(ckpt)==read_json(LOCK)["plan"]["models"][name]
    info=[]
    gt=[]
    items=[]
    start=now()
    print(start,name,len(paths),"fixed training images",flush=True)
    for i,(x,target,thin) in enumerate(read_images(ds,paths,1)):
        file,_,sid=paths[i]
        assert thin.any() and x.shape==(1,3,640,640)
        decoded,raw=net(x)
        logits=raw["boxes"][0].T
        assert logits.shape==(8400,64)
        pred=xywh2xyxy(decoded[0,:4].T).numpy()
        score,cls=decoded[0,4:].max(0)
        keep=torch.nonzero(score>=.001).flatten().numpy()
        label=target[0,:,0].numpy().astype(int)
        truth=xywh2xyxy(target[0,:,1:]).numpy()
        score=score.numpy()
        cls=cls.numpy()
        ov=ious(truth.astype(float),pred[keep].astype(float))
        ov[cls[keep][None,:]!=label[:,None]]=-1
        owner=ov.argmax(axis=0)
        for j,c in enumerate(label):
            index=len(info)
            info.append([file.name,str(sid),str(j+1),net.names[c],str(int(thin[0,j]))])
            gt.append(truth[j])
            ok=np.flatnonzero((owner==j)&(ov[j]>=.5))
            sel=ok[np.argsort(-score[keep[ok]],kind="stable")[:10]]
            if len(sel):
                chosen=keep[sel]
                items.append((np.full(len(sel),index,dtype=np.int32),chosen.astype(np.int32),score[chosen],
                              logits[chosen].numpy(),pred[chosen],ov[j,sel]))
        if (i+1)%100==0:
            print(now(),name,i+1,"frames",flush=True)
    rec=np.array(info)
    mat=np.stack(gt)
    keys=("labels","cell","prob","logit","boxes","true_iou")
    arr={k:np.concatenate(q) for k,q in zip(keys,zip(*items))}
    gap=check(rec,gt=mat,**arr)
    assert (rec[:,4]=="1").sum()=={"neu":559,"gc10":561}[ds]
    CACHE.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".partial.npz")
    assert not tmp.exists()
    np.savez_compressed(tmp,records=rec,gt=mat,**arr,dataset=ds,seed=s,model=digest(ckpt),lock=digest(LOCK),
                        started=start,finished=now())
    tmp.rename(path)
    print(now(),name,len(rec),len(arr["labels"]),gap,digest(path),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("lock","collect"))
    if ap.parse_args().mode=="lock":
        freeze()
    else:
        assert read_json(LOCK)["plan"]==signature()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(0)
        for ds in DATA:
            verify_data(ds)
            for s in SEEDS:
                measure(ds,s)
