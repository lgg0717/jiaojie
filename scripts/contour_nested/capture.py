"""Capture each single-fold detector on the other two folds, and each student on its own outer holdout."""
from scripts.contour_nested import layout as L,train
from scripts.contour_nested.layout import (ROOT,RUNS,OUT,DATA,ORDER,NC,Path,sys,np,torch,yaml,cv2,
                                           signed,digest,read_json,put,timestamp)
from scripts.contour_gc import candidates as coil,partition as part,prior
from scripts.crossfit import samples,capture as neu
from scripts.crossfit.capture import checks,VIEWS
from models.contour.evidence import collect
from ultralytics.nn.tasks import load_checkpoint
from collections import defaultdict

LOCK=OUT/"capture_lock.json"
STORE=RUNS/"contour_nested_candidates"
WINDOW={"neu":(16,16,656,656),"gc10":coil.WINDOW}


def inputs():
    return signed([L.MEM,L.DOC,train.LOCK,Path(__file__),Path(L.__file__),Path(train.__file__),
      Path(samples.__file__),Path(neu.__file__),Path(coil.__file__),Path(part.__file__),Path(prior.__file__),
      ROOT/"models/contour/evidence.py",ROOT/".venv/Lib/site-packages/ultralytics/utils/nms.py",
      ROOT/".venv/Lib/site-packages/ultralytics/nn/tasks.py",neu.LOCK,coil.LOCK,
      *[q/f"fold{k}.json" for q in (neu.STORE,coil.STORE) for k in range(3)]])


def partition(ds,k): return L.split(ds,"inner",k)["train"]


def paths(ds,kind,i,j,view):
    assert ds in DATA and kind in ("teacher","inner","student") and view in VIEWS
    assert i in range(3) and j in range(3)
    assert (kind=="inner" and i!=j) or (kind!="inner" and i==j and view=="original")
    if kind=="teacher":
        return neu.file_for(i,view) if ds=="neu" else coil.destination(i,view)
    return STORE/ds/f"{kind}{i}_on{j}"/(view+".npz")


def outer(ds,k,full=False):
    p=paths(ds,"teacher",k,k,"original")
    meta=read_json((neu.STORE if ds=="neu" else coil.STORE)/f"fold{k}.json")
    assert meta["weight"]==digest(L.source(ds,k)) and meta["held"]==partition(ds,k)
    assert meta["outputs"]["original"]==digest(p)
    if full:
        if ds=="neu": neu.verify(k,L.images.verify())
        else: coil.confirm(k)
    return p


def receipt(ds,kind,i,j): return paths(ds,kind,i,j,"original").parent/"receipt.json"


def check(ds,kind,i,j):
    a=read_json(receipt(ds,kind,i,j))
    assert a["lock"]==digest(LOCK) and a["images"]==partition(ds,j) and a["target"]==j and a["source"]==i
    assert a["model"]==train.inspect(ds,kind,i)["last"]
    assert not set(a["images"]).intersection(L.split(ds,kind,i)["train"])
    views=VIEWS if kind=="inner" else ("original",)
    assert a["files"]=={v:digest(paths(ds,kind,i,j,v)) for v in views}
    return a


@torch.inference_mode()
def generate(ds,kind,i):
    d=train.inspect(ds,kind,i)
    net,ckpt=load_checkpoint(L.run(ds,kind,i)/"weights/last.pt",device="cuda:0",fuse=True)
    assert ckpt["training_only"] and ckpt["nesting"]==(ds,kind,i) and ckpt["epoch"]+1==d["epochs"]
    assert net.model[-1].nc==NC[ds] and net.yaml["steel_architecture"]==("r0" if kind=="inner" else "section")
    net.float().eval()
    if ds=="gc10":
        raw=part.training_pixels()
        table=part.table()
    views=VIEWS if kind=="inner" else ("original",)
    for j in range(3):
        if (kind=="inner")==(j==i): continue
        f=receipt(ds,kind,i,j)
        if f.exists():
            check(ds,kind,i,j)
            continue
        names=partition(ds,j)
        membership=read_json(L.run(ds,kind,i)/"membership.json")
        assert not set(names).intersection(membership["train"]) and set(names)<=set(membership["held"])
        f.parent.mkdir(parents=True,exist_ok=False)
        stamp=timestamp()
        items={v:defaultdict(list) for v in views}
        for b in range(0,len(names),8):
            chunk=names[b:b+8]
            x=neu.pixels(chunk) if ds=="neu" else coil.train_image(raw,[table[n]["index"] for n in chunk])
            for v in views:
                xx=x if v=="original" else x.flip(-1)
                y=net(xx)
                obs,keep=collect(xx,y,WINDOW[ds])
                checks(obs,y[0],keep)
                for key,t in obs.items(): items[v][key].append(t.cpu().numpy())
        for v in views:
            a={k:np.concatenate(values) for k,values in items[v].items()}
            assert all(len(x)==len(names) and np.isfinite(x).all() for x in a.values())
            assert np.all(a["window"]==WINDOW[ds]) and a["scores"].shape[-1]==NC[ds]
            with paths(ds,kind,i,j,v).open("xb") as stream: np.savez_compressed(stream,**a)
        put(f,dict(files={v:digest(paths(ds,kind,i,j,v)) for v in views},images=names,lock=digest(LOCK),
            dataset=ds,mode=kind,source=i,target=j,model=d["last"],started=stamp,finished=timestamp(),native_nms_equal=True))
        check(ds,kind,i,j)
        print(timestamp(),ds,kind,i,"on",j,len(names),flush=True)


def load(ds,kind,i,j,v):
    if kind=="teacher": outer(ds,i)
    else: check(ds,kind,i,j)
    with np.load(paths(ds,kind,i,j,v),allow_pickle=False) as f: obs=dict(f)
    names=partition(ds,j)
    loader=samples.annotations if ds=="neu" else prior.annotations
    y=loader(names,v=="fliplr")
    assert len(y)==len(obs["count"]) and np.all(obs["window"]==WINDOW[ds]) and obs["scores"].shape[-1]==NC[ds]
    assert all(len(x)==len(y) for x in obs.values())
    return obs,y


def verify(ds):
    assert ds in DATA and read_json(LOCK)["files"]==inputs()
    names=[];receipts={}
    for k in range(3):
        outer(ds,k,True)
        names.extend(check(ds,"student",k,k)["images"])
        receipts.update(signed([receipt(ds,"student",k,k)]))
        for j in range(3):
            if j==k:continue
            check(ds,"inner",k,j)
            receipts.update(signed([receipt(ds,"inner",k,j)]))
    assert sorted(names)==sorted(L.table(ds)) and len(names)==len(set(names))
    put(OUT/f"{ds}_capture.json",dict(receipts=receipts,images=len(names),lock=digest(LOCK),only_train=True))
    print("verified",ds,len(names),flush=True)


if __name__=="__main__":
    assert Path.cwd()==ROOT and sys.dont_write_bytecode and __debug__
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if sys.argv[1:]==["lock"]:
        assert not LOCK.exists() and not STORE.exists()
        train.verify_lock()
        for ds in DATA:
            for k in range(3): outer(ds,k,True)
        put(LOCK,dict(files=inputs(),created=timestamp(),views=VIEWS,training_only=True,inner_views=2,outer_views=1,
                      batch=8,precision="FP32",nms=[.001,.7,300],windows=WINDOW))
        print(digest(LOCK),flush=True)
    else:
        action,ds=sys.argv[1:]
        assert action in ("run","verify") and ds in DATA and read_json(LOCK)["files"]==inputs()
        if action=="run":
            for kind in L.KINDS:
                for k in range(3): generate(ds,kind,k)
        verify(ds)
