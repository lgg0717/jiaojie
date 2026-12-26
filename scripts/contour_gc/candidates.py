"""Generate only held-train proposals, with a single fixed view and its mirror for fitting."""
from scripts.contour_gc import fold_train as folds, partition as part, protocol as p,prior
from scripts.contour_gc.protocol import (ROOT,RUNS,OUT,DATA,DOC,REF,SHAPE,WINDOW,HW,SEEDS,sys,Path,np,yaml,
                                         put,read_json,digest,signed)
from scripts.crossfit.capture import checks,VIEWS
from scripts.crossfit import samples
from scripts.metrics import match,groups
from scripts.train import torch,timestamp
from models.contour.evidence import collect,REFINE
from models.contour.features import batch_features
from ultralytics.nn.tasks import load_checkpoint
from collections import defaultdict
import cv2

STORE=RUNS/"contour_gc_candidates"
LOCK=OUT/"capture_lock.json"
IOU=np.linspace(.50,.95,10,dtype=np.float32)


def inputs():
    return signed([Path(__file__),Path(p.__file__),Path(part.__file__),Path(folds.__file__),Path(prior.__file__),
       DATA,REF,DOC,part.FOLDS,folds.LOCK,prior.LOCK,ROOT/"scripts/crossfit/capture.py",Path(samples.__file__),
       ROOT/"scripts/metrics.py",ROOT/"models/contour/evidence.py",ROOT/"models/contour/features.py",
       ROOT/".venv/Lib/site-packages/ultralytics/utils/nms.py",ROOT/".venv/Lib/site-packages/ultralytics/nn/tasks.py"])


def train_image(raw,ix):
    y=np.full((len(ix),*SHAPE),114,np.uint8)
    x0,y0,x1,y1=WINDOW
    assert (y1-y0,x1-x0)==HW and SHAPE[1]-x1==x0 and SHAPE[0]-y1==y0+1
    y[:,y0:y1,x0:x1]=raw[ix]
    return torch.from_numpy(y).unsqueeze(1).expand(-1,3,-1,-1).contiguous().cuda().float()/255.


def destination(k,v):
    assert k in range(3) and v in VIEWS
    return STORE/f"fold{k}_{v}.npz"


def confirm(k):
    assert read_json(LOCK)["files"]==inputs()
    meta=folds.inspect(k)
    r=read_json(STORE/f"fold{k}.json")
    assert r["lock"]==digest(LOCK) and r["weight"]==meta["last"]
    assert r["held"]==part.membership(k)["held"] and r["outputs"]=={v:digest(destination(k,v)) for v in VIEWS}
    return r


@torch.inference_mode()
def run(k):
    assert read_json(LOCK)["files"]==inputs()
    meta=folds.inspect(k)
    STORE.mkdir(parents=True,exist_ok=True)
    path=STORE/f"fold{k}.json"
    if path.exists(): return confirm(k)
    assert not any(destination(k,v).exists() for v in VIEWS)
    t=part.table(True)
    names=part.membership(k)["held"]
    assert all(t[n]["fold"]==k for n in names)
    raw=part.training_pixels()
    model,ckpt=load_checkpoint(folds.work(k)/"weights/last.pt",device="cuda:0",fuse=True)
    assert ckpt["training_only"] and ckpt["epoch"]==99 and model.model[-1].nc==10
    assert model.yaml["steel_architecture"]=="r0" and getattr(model.model[-1].dfl,"mode","base")=="base"
    model.float().eval()
    started=timestamp()
    views={v:defaultdict(list) for v in VIEWS}
    for j in range(0,len(names),8):
        batch=train_image(raw,[t[n]["index"] for n in names[j:j+8]])
        for v in VIEWS:
            x=batch if v=="original" else batch.flip(-1)
            y=model(x)
            obs,dets=collect(x,y,WINDOW)
            checks(obs,y[0],dets)
            for key,a in obs.items(): views[v][key].append(a.cpu().numpy())
    totals={}
    for v in VIEWS:
        a={key:np.concatenate(z) for key,z in views[v].items()}
        assert all(len(z)==len(names) and np.isfinite(z).all() for z in a.values())
        assert a["scores"].shape[-1]==10 and np.all(a["window"]==WINDOW)
        totals[v]=int(a["count"].sum())
        with destination(k,v).open("xb") as f: np.savez_compressed(f,**a)
    put(path,dict(held=names,weight=meta["last"],lock=digest(LOCK),started=started,finished=timestamp(),
         outputs={v:digest(destination(k,v)) for v in VIEWS},proposals=totals,native_nms_equal=True))
    return confirm(k)


def frames(rows,labels):
    ans=[]
    for a,y in zip(rows,labels,strict=True):
        a=np.asarray(a,dtype=np.float32).reshape(-1,6)
        assert (a[:,5]>=0).all() and (a[:,5]<10).all() and np.isfinite(a).all() and (np.diff(a[:,4])<=0).all()
        ans.append(dict(y,boxes=a[:,:4].tolist(),scores=a[:,4].tolist(),classes=a[:,5].astype(int).tolist(),
                        ious=samples.iou(y["truth"],a[:,:4]).tolist()))
    return ans


def targets(rows,labels):
    # Same class-agnostic supervision code as NEU, with GC10 class IDs left intact.
    q=np.zeros((len(labels),REFINE),dtype=np.float32)
    overlap=np.zeros_like(q)
    thin=np.zeros_like(q,dtype=bool)
    ref=np.zeros((*q.shape,4),dtype=np.float32)
    for i,f in enumerate(frames(rows,labels)):
        mask=groups(f)["all"]
        n=min(REFINE,len(f["scores"]))
        if not len(mask) or not n: continue
        q[i,:n]=(match(f,mask,IOU)[:n]>=0).mean(1)
        same=np.asarray(f["targets"])[:,0,None]==np.asarray(f["classes"])[None,:n]
        ov=np.asarray(f["ious"])[:,:n]*same
        j=ov.argmax(0)
        overlap[i,:n]=ov.max(0)
        ref[i,:n]=np.asarray(f["truth"])[j]
        thin[i,:n]=groups(f)["slender"][j]&(ov.max(0)>.30)
    return dict(quality=q,overlap=overlap,reference=ref,thin=thin)


def load(k,v):
    info=confirm(k)
    with np.load(destination(k,v),allow_pickle=False) as f: obs=dict(f)
    y=prior.annotations(info["held"],v=="fliplr")
    rows=samples.native(obs)
    assert len(rows)==len(y) and sum(int(groups(f)["slender"].sum()) for f in y)==187
    geo=batch_features(obs)
    t=targets(rows,y)
    assert all(np.isfinite(z).all() for z in (*geo.values(),*t.values()))
    return geo,t,rows,y


def main():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    action=sys.argv[1]
    if action=="lock":
        assert not LOCK.exists() and not STORE.exists()
        folds.verify()
        put(LOCK,dict(files=inputs(),created=timestamp(),views=VIEWS,train_only=True,checkpoint=100,
                      batch=8,precision="FP32",nms=[.001,.7,300],shape=SHAPE,window=WINDOW))
        print(digest(LOCK),flush=True)
    else:
        assert action in ("run","verify")
        for k in list(map(int,sys.argv[2:])) or range(3):
            info=run(k) if action=="run" else confirm(k)
            print(k,info["proposals"],info["weight"],flush=True)


if __name__=="__main__": main()
