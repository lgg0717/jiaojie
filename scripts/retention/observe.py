"""Measure whether deleting an actual channel group removes support for an annotated steel target.
Training images only. No update step, validation output, threshold fitting or checkpoint selection.
"""
from scripts.subspace.sample import torch,cv2,read_images,sample_set,xywh2xyxy
from scripts.subspace.gate import ROOT,RUNS,read_json,digest,DATA,SEEDS
from scripts.edge_init import pretrained,state_hash
from scripts.train import write_json
from models.retention.circuit import candidates,install,uninstall
from ultralytics.utils.tal import make_anchors
from pathlib import Path
import numpy as np
import json,argparse,time
from datetime import datetime

REP=ROOT/"reports/retention"
WORK=RUNS/"retention"
THRESHOLDS=tuple(i/100 for i in range(50,96,5))
SOURCES=("scripts/retention/observe.py","models/retention/circuit.py","scripts/subspace/sample.py",
         "scripts/edge_init.py","models/regression.py")


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def setup():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False


def geometry(truth,thin,raw):
    """Positive search domain is defined by annotated geometry alone."""
    xy,steps=make_anchors(raw["feats"],[8,16,32])
    xy=xy*steps
    assert xy.shape==(8400,2)
    ind,ordinal=torch.where((truth[:,:,3:5]>0).all(2))
    cls=truth[ind,ordinal,0].long()
    boxes=xywh2xyxy(truth[ind,ordinal,1:])
    inside=((xy[None,:,:]>boxes[:,None,:2])&(xy[None,:,:]<boxes[:,None,2:])).all(2)
    gt,grid=torch.where(inside)
    assert gt.numel()>0
    return dict(b=boxes,frame=ind,row=ordinal,cat=cls,slender=thin[ind,ordinal],g=gt,grid=grid,
                n=len(ind),index=ind[gt],width=truth[ind,ordinal,3:],count=inside.sum(1))


def utility(pred,lookup):
    """Maximum same-category confidence satisfying each IoU cutoff for each annotated box."""
    t=lookup
    k=t["g"]
    idx=t["index"]
    grid=t["grid"]
    proposal=pred.transpose(1,2)[idx,grid]
    box=xywh2xyxy(proposal[:,:4])
    gt=t["b"][k]
    a=torch.maximum(gt[:,:2],box[:,:2])
    b=torch.minimum(gt[:,2:],box[:,2:])
    inter=(b-a).clamp(min=0).prod(1)
    iou=inter/((gt[:,2:]-gt[:,:2]).prod(1)+(box[:,2:]-box[:,:2]).prod(1)-inter).clamp(min=1.e-7)
    scores=proposal.gather(1,(t["cat"][k,None]+4))
    cuts=torch.tensor(THRESHOLDS,device=pred.device,dtype=pred.dtype)
    ok=iou[:,None]>=cuts[None,:]
    vals=scores*ok
    best=pred.new_zeros((t["n"],len(THRESHOLDS)))
    best.scatter_reduce_(0,k[:,None].expand_as(vals),vals,"amax",include_self=True)
    return best


def sanity(ref,lookup,output):
    """Brute force all 8400 cells for an independent cross-check of the sparse implementation."""
    from ultralytics.utils.metrics import box_iou
    grid,steps=make_anchors(ref[1]["feats"],[8,16,32])
    xy=grid*steps
    for t in range(lookup["n"]):
        c=int(lookup["cat"][t])
        b=lookup["b"][t]
        cand=ref[0][int(lookup["frame"][t])].T
        use=(xy[:,0]>b[0])&(xy[:,1]>b[1])&(xy[:,0]<b[2])&(xy[:,1]<b[3])
        assert int(use.sum())==int(lookup["count"][t])
        ious=box_iou(b[None],xywh2xyxy(cand[:,:4]))[0]
        for j,cut in enumerate(THRESHOLDS):
            take=use&(ious>=cut)
            val=cand[take,4+c].max() if take.any() else 0.
            assert abs(float(output[t,j])-float(val))<1.e-6


def fields(lookup,paths,names):
    a=lookup
    out=[]
    for h in range(a["n"]):
        i,r,c=map(int,(a["frame"][h],a["row"][h],a["cat"][h]))
        w,ht=map(float,a["width"][h])
        out.append(dict(image=paths[i][0].name,ordinal=r+1,cls=names[c],category=c,thin=bool(a["slender"][h]),
                        w=w,h=ht,points=int(a["count"][h])))
    return out


def precheck(ds):
    orig,file=pretrained(ds,42,"fullspan",torch.device("cuda:0"))
    bank=candidates(orig)
    assert len(bank)==208
    part=sample_set(ds)[0][:8]
    x,gt,thin=next(read_images(ds,part,8))
    x=x.cuda()
    a=orig(x)
    grid=geometry(gt.cuda(),thin.cuda(),a[1])
    base=utility(a[0],grid)
    assert torch.isfinite(base).all()
    sanity(a,grid,base)
    for j in [0,len(bank)//2,len(bank)-1]:
        handles=install(orig,{bank[j]["key"]:bank[j]["removed"]})
        try:
            b=orig(x)
        finally:
            uninstall(handles)
        m=utility(b[0],grid)
        sanity(b,grid,m)
        assert m.shape==base.shape
    torch.testing.assert_close(orig(x)[0],a[0],atol=0,rtol=0)
    print(ds,grid["n"],"targets",len(bank),"candidate groups verified")


def path_key(ds,seed,parent):
    return WORK/"probes"/f"{ds}_{parent}_s{seed}"


@torch.inference_mode()
def capture(ds,seed,parent="fullspan"):
    dest=path_key(ds,seed,parent)
    assert not dest.exists()
    started=stamp()
    clock=time.perf_counter()
    net,file=pretrained(ds,seed,parent,torch.device("cuda:0"))
    old=state_hash(net)
    fit,_=sample_set(ds)
    assert len(fit)==192
    bank=candidates(net)
    assert len(bank)==208
    truth,probe=[],[]
    for start,(x,gt,thin) in enumerate(read_images(ds,fit,16)):
        x=x.cuda()
        initial=net(x)
        loc=geometry(gt.cuda(),thin.cuda(),initial[1])
        truth+=fields(loc,fit[16*start:16*start+16],net.names)
        base=utility(initial[0],loc)
        out=[base]
        for b in bank:
            handles=install(net,{b["key"]:b["removed"]})
            try:
                out.append(utility(net(x)[0],loc))
            finally:
                uninstall(handles)
        probe.append(torch.stack(out).cpu().numpy())
        torch.testing.assert_close(utility(net(x)[0],loc),base,atol=0,rtol=0)
        print(stamp(),ds,seed,"batch",start+1,"GT",len(truth),flush=True)
    m=np.concatenate(probe,axis=1)
    assert m.shape==(1+len(bank),len(truth),10)
    assert np.isfinite(m).all() and 0<=m.min()<=m.max()<=1 and (np.diff(m,axis=2)<=0).all()
    assert len(truth)==len({(r["image"],r["ordinal"]) for r in truth})
    assert old==state_hash(net)
    assert (len(truth),sum(t["thin"] for t in truth))==dict(neu=(414,140),gc10=(311,100))[ds]
    dest.mkdir(parents=True)
    np.savez_compressed(dest/"confidence.npz",utility=m)
    result=dict(dataset=ds,seed=seed,parent=parent,original=file.relative_to(ROOT).as_posix(),sha256=digest(file),
                sources={p:digest(ROOT/p) for p in SOURCES},library=torch.__version__,device=torch.cuda.get_device_name(0),
                thresholds=list(THRESHOLDS),images=[p.name for p,_,_ in fit],bank=bank,truth=truth,raw=digest(dest/"confidence.npz"),
                started=started,finished=stamp(),seconds=time.perf_counter()-clock)
    write_json(dest/"summary.json",result)
    print(stamp(),ds,seed,m.shape,result["seconds"],flush=True)


def read_probe(ds,seed=42,parent="fullspan"):
    folder=path_key(ds,seed,parent)
    rec=read_json(folder/"summary.json")
    assert (rec["dataset"],rec["seed"],rec["parent"])==(ds,seed,parent)
    assert rec["sha256"]==digest(ROOT/rec["original"])
    assert rec["sources"]=={p:digest(ROOT/p) for p in SOURCES}
    assert rec["thresholds"]==list(THRESHOLDS)
    assert rec["raw"]==digest(folder/"confidence.npz")
    with np.load(folder/"confidence.npz",allow_pickle=False) as saved:
        mat=saved["utility"]
    assert mat.shape==(209,len(rec["truth"]),10) and np.isfinite(mat).all()
    return rec,mat


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["check","neu","gc10"])
    args=p.parse_args()
    setup()
    with torch.inference_mode():
        if args.mode=="check":
            for ds in DATA:
                precheck(ds)
        else:
            capture(args.mode,42)
