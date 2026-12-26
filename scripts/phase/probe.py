"""Pre-registered integer translations of complete annotated training images. No updated weights."""
import argparse
from pathlib import Path
from fractions import Fraction
from itertools import product
import json,hashlib,os,csv
from scripts.stripe.gate import ROOT,RUNS,SEEDS,DATA,read_json,digest,now,verify_data
from scripts.subspace.sample import read_images,xywh2xyxy
from scripts.retention.observe import setup
from scripts.edge_init import cv2,np,torch,pretrained,source_id
from torch.nn import functional as F

REPORT=ROOT/"reports/phase"
STORAGE=RUNS/"phase/translation"
LOCK=REPORT/"probe_lock.json"
STRIDES=(8,16,32)
PAD=64
SIDE=640+PAD*2
SLOTS=sum((SIDE//s)**2 for s in STRIDES)
FILES=("scripts/phase/probe.py","scripts/phase/__init__.py","scripts/phase/contrast.py",
       "scripts/subspace/sample.py","scripts/edge_init.py","scripts/retention/observe.py","scripts/support.py",
       "reports/phase/训练图检查预设.md","reports/stripe/results.json","reports/stripe/inventory.json",
       "reports/stripe/study_lock.json","configs/neu.yaml","configs/gc10.yaml","configs/steel.yaml")


def separation(d):
    return tuple(min(Fraction(d%s,s),1-Fraction(d%s,s)) for s in STRIDES)


DELTA=max(range(1,33),key=lambda d:min(separation(d)))
OFFSETS=[(0,0)]+[(d,0) if axis==0 else (0,d) for k in (DELTA,32) for axis in (0,1) for d in (-k,k)]
assert DELTA==11 and list(map(float,separation(11)))==[.375,.3125,.34375] and not any(separation(32))
assert len(set(OFFSETS))==9 and SLOTS==12096


def selected(ds):
    paths=sorted((ROOT/"data"/ds/"images/train").glob("*.jpg"),key=lambda p:p.name)
    assert len(paths)==dict(neu=1296,gc10=1840)[ds]
    wh=np.array((200,200) if ds=="neu" else (2048,1000))
    kept=[]
    for p in paths:
        ann=p.parents[2]/"labels/train"/(p.stem+".txt")
        if not ann.exists():
            continue
        t=np.fromstring(ann.read_text("utf-8-sig"),sep=" ").reshape(-1,5)
        u=t[:,3:]*wh
        if len(t) and (u.max(axis=1)>=4*u.min(axis=1)).any():
            kept.append((p,None,source_id(ds,p.name)))
    assert kept
    return kept


def plan():
    assert read_json(ROOT/"reports/stripe/results.json")["outcome"]=="stop_neu"
    src={n:digest(ROOT/n) for n in FILES}
    refs={}
    names={}
    for ds in DATA:
        verify_data(ds)
        names[ds]=[p.name for p,_,_ in selected(ds)]
        for seed in SEEDS:
            name=f"{ds}_r0_s{seed}"
            record=read_json(RUNS/name/"record.json")
            assert record["epochs"]==100 and record["status"]=="completed" and record["spec"]["loss"]=="base"
            assert record["last_sha256"]==digest(RUNS/name/"weights/last.pt")
            refs[name]=record["last_sha256"]
    return dict(files=src,parents=refs,images=names,offsets=[list(o) for o in OFFSETS],pad=PAD,side=SIDE,
                steps=list(STRIDES),columns=SLOTS,bootstrap=5000,seed=20261218,split="train")


def freeze():
    assert not LOCK.exists() and not STORAGE.exists()
    p=plan()
    with LOCK.open("x",encoding="utf-8") as out:
        json.dump(dict(created=now(),plan=p),out,ensure_ascii=False,indent=2)
    print(now(),digest(LOCK),{k:len(v) for k,v in p["images"].items()},OFFSETS,flush=True)


def views(x):
    # F.pad copies the exact same core pixels; it adds no interpolated or generated samples.
    return torch.cat([F.pad(x,(PAD+dx,PAD-dx,PAD+dy,PAD-dy),value=114/255.) for dx,dy in OFFSETS],dim=0)


def readings(pred,boxes,categories):
    # pred: V,C,N, boxes: V,T,4. Maximise the joint response over *all* anchors.
    V,C,N=pred.shape
    assert V==9 and N==SLOTS and C in (10,14)
    cand=xywh2xyxy(pred[:,:4].transpose(1,2))
    area=(cand[:,:,2:]-cand[:,:,:2]).clamp_min(0).prod(2)
    size=(boxes[:,:,2:]-boxes[:,:,:2]).prod(2)
    overlap=(torch.minimum(boxes[:,:,None,2:],cand[:,None,:,2:])-
             torch.maximum(boxes[:,:,None,:2],cand[:,None,:,:2])).clamp_min(0).prod(-1)
    iou=overlap/(size[:,:,None]+area[:,None,:]-overlap).clamp_min(1.e-9)
    conf=pred[:,4:].index_select(1,categories)
    quality,idx=(iou*conf).max(-1)
    val=lambda x:torch.gather(x,2,idx[:,:,None])[:,:,0]
    winner=torch.gather(cand,1,idx[:,:,None].expand(-1,-1,4))
    got=torch.cat((torch.stack((quality,val(conf),val(iou),idx.float()),dim=-1),winner),dim=-1)
    return got.transpose(0,1).contiguous().cpu().numpy()


def reference(pred,boxes,categories):
    # Independent 64-bit CPU check across all cells; compare maxima rather than the argmax of ties.
    raw=pred.detach().double().cpu().numpy().transpose(0,2,1)
    checks=[]
    for v,frame in enumerate(raw):
        lo=frame[:,:2]-frame[:,2:4]*.5
        hi=frame[:,:2]+frame[:,2:4]*.5
        for t,b in enumerate(boxes[v].double().cpu().numpy()):
            inter=np.maximum(0,np.minimum(b[2:],hi)-np.maximum(b[:2],lo)).prod(-1)
            union=(b[2:]-b[:2]).prod()+(hi-lo).prod(-1)-inter
            checks.append(float(np.max(frame[:,4+int(categories[t])]*inter/union)))
    return np.array(checks).reshape(9,len(categories)).T


def prefix(ds,s):
    return STORAGE/f"{ds}_r0_s{s}.npz"


@torch.inference_mode()
def measure(ds,s):
    setup()
    path=prefix(ds,s)
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            assert str(f["lock"])==digest(LOCK) and str(f["dataset"])==ds and int(f["seed"])==s
        print("already recorded",path.name,flush=True)
        return
    part=[(ROOT/"data"/ds/"images/train"/name,None,source_id(ds,name)) for name in read_json(LOCK)["plan"]["images"][ds]]
    model,ckpt=pretrained(ds,s,"r0",torch.device("cuda"))
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert digest(ckpt)==read_json(LOCK)["plan"]["parents"][f"{ds}_r0_s{s}"]
    steps=torch.tensor(OFFSETS,device="cuda",dtype=torch.float32)
    shift=(steps+PAD).repeat(1,2)[:,None,:]
    info=[]
    values=[]
    error=[]
    start=now()
    print(start,ds,s,len(part),"images",SLOTS,"positions",flush=True)
    for idx,(x,gt,thin) in enumerate(read_images(ds,part,1)):
        file,_,source=part[idx]
        assert thin.any() and x.shape==(1,3,640,640)
        assert (gt[0,:,3:]>0).all()
        labels=gt[0,:,0].long()
        boxes=xywh2xyxy(gt[0,:,1:]).cuda()[None]+shift
        assert boxes.min()>=0 and boxes.max()<=SIDE
        images=views(x.cuda())
        pred=model(images)[0].float()
        out=readings(pred,boxes,labels.cuda())
        assert np.isfinite(out).all() and (out[:,:,:3]>=0).all() and (out[:,:,:3]<=1.00001).all()
        if idx%59==0 or idx==len(part)-1:
            for j,(u,v) in enumerate(OFFSETS):
                assert torch.equal(images[j,:,PAD+v:PAD+v+640,PAD+u:PAD+u+640].cpu(),x[0])
            err=float(np.max(np.abs(out[:,:,0]-reference(pred,boxes,labels))))
            assert err<1.e-4,err
            error.append([idx,err])
        for j in range(len(labels)):
            c,cx,cy,w,h=gt[0,j].tolist()
            info.append([file.name,str(source),str(j+1),model.names[int(c)],str(int(thin[0,j])),"x" if w>=h else "y",
                         str(cx),str(cy),str(w),str(h)])
        values.append(out)
        if (idx+1)%100==0:
            print(now(),ds,s,idx+1,len(info),flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".new.npz")
    assert not tmp.exists()
    np.savez_compressed(tmp,lock=digest(LOCK),dataset=ds,seed=s,records=np.asarray(info),measurements=np.concatenate(values,0),
                        checks=np.asarray(error),offsets=np.asarray(OFFSETS),started=start,finished=now())
    tmp.rename(path)
    print(now(),path.name,len(info),digest(path),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["freeze","run","check"])
    opt=ap.parse_args()
    if opt.mode=="freeze":
        freeze()
    else:
        assert read_json(LOCK)["plan"]==plan()
        if opt.mode=="run":
            for ds in DATA:
                for seed in SEEDS:
                    measure(ds,seed)
        print("frozen training-image protocol verified",digest(LOCK))
