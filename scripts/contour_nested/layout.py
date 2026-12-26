"""Immutable train-only group membership. The two outer folds are the sole source for teacher and student."""
from scripts.contour_gc import protocol as gc,partition as coils,fold_train as gc_fit
from scripts.contour_gc.protocol import (ROOT,RUNS,Path,sys,np,yaml,signed,put,digest,read_json,history)
from scripts.crossfit import folds as images,trial as neu_fit
from scripts.train import torch,timestamp
from scripts.edge_init import ticket
from collections import defaultdict
import cv2,shutil,hashlib

OUT=ROOT/"reports/contour_nested"
DOC=OUT/"验证设计.md"
MEM=OUT/"membership.json"
DATA=("neu","gc10")
KINDS=("inner","student")
ORDER=[(ds,kind,k) for ds in DATA for kind in KINDS for k in range(3)]
PRE=ROOT/"weights/yolo11n.pt"
STEEL=ROOT/"configs/steel.yaml"
TRANSFER=ROOT/"configs/transfer.yaml"
NC={"neu":6,"gc10":10}
COST={"neu":(1863714,4788992000),"gc10":gc.DETECTOR}
BASE={"neu":(2591010,6504960000),"gc10":gc.REFERENCE}
COUNTS={"neu":(432,432,432),"gc10":(615,612,613)}


def run(ds,kind,k):
    assert (ds,kind,k) in ORDER
    return RUNS/f"nested_{ds}_{kind}{k}"


def teacher(ds,k):
    assert ds in DATA and k in range(3)
    return RUNS/f"cf_{ds}_fold{k}"


def source(ds,k,full=False):
    path=teacher(ds,k)
    if full:
        if ds=="neu": neu_fit.reviewed(k,images.verify())
        else:
            gc_fit.inspect(k)
            coils.private(path,k,False)
    a=read_json(path/"record.json")
    file=path/"weights/last.pt"
    assert a["status"]=="completed" and a["epochs"]==len(history(path))==100 and a["last"]==digest(file)
    assert not (path/"weights/best.pt").exists() and not a["spec"]["val"] and a["spec"]["seed"]==912+k
    assert read_json(path/"membership.json")==split(ds,"student",k)
    return file


def table(ds):
    assert ds in DATA
    return read_json(images.MANIFEST if ds=="neu" else coils.FOLDS)["images"]


def split(ds,kind,k):
    assert (ds,kind,k) in ORDER
    rows=table(ds)
    keys=sorted(rows)
    train=[n for n in keys if (rows[n]["fold"]==k)==(kind=="inner")]
    taken=set(train)
    held=[n for n in keys if n not in taken]
    assert len(train)+len(held)==sum(COUNTS[ds])
    assert len(train if kind=="inner" else held)==COUNTS[ds][k]
    for field in (("pixels","cluster") if ds=="neu" else ("pixels","cluster","coil","resized")):
        assert not {rows[n][field] for n in train}.intersection(rows[n][field] for n in held)
    return dict(train=train,held=held)


def subset(path,ds,kind,k,create):
    members=split(ds,kind,k)
    assert path.resolve()==path and path.parent==RUNS and path.name.startswith("nested_")
    if create: put(path/"membership.json",members)
    assert read_json(path/"membership.json")==members
    if ds=="neu":
        return neu_fit.subset(path,members,create)
    if kind=="student":
        return coils.private(path,k,create)
    # Exactly one GC10 fold for inner training, including a private copy of each resized frame in fold order.
    dest=path/"subset"
    for sub,ext in (("images",".jpg"),("labels",".txt")):
        folder=dest/sub/"train"
        if create: folder.mkdir(parents=True,exist_ok=False)
        names=[Path(n).stem+ext for n in members["train"]]
        for n in names:
            p=coils.BASE/sub/"train"/n
            f=folder/n
            assert f.resolve()==f and p.resolve()==p
            if create: shutil.copyfile(p,f)
            assert digest(p)==digest(f)
        assert sorted(q.name for q in folder.iterdir())==names
    cfg=dict(path=dest.as_posix(),train="images/train",val="images/train",
             names=yaml.safe_load(gc.DATA.read_text("utf-8-sig"))["names"])
    f=dest/"subset.yaml"
    if create:
        with f.open("x",encoding="utf8") as stream: yaml.safe_dump(cfg,stream,sort_keys=False)
    assert yaml.safe_load(f.read_text("utf8"))==cfg
    bank=dest/"train.gray"
    meta=table(ds)
    if create:
        full=coils.training_pixels()
        with bank.open("xb") as z:
            for n in members["train"]: z.write(full[meta[n]["index"]].tobytes())
    a=np.memmap(bank,dtype=np.uint8,mode="r",shape=(len(members["train"]),*gc.HW))
    assert a.size==bank.stat().st_size
    for i,n in enumerate(members["train"]):
        assert hashlib.sha256(cv2.cvtColor(a[i],cv2.COLOR_GRAY2BGR)).hexdigest()==meta[n]["resized"]
    return f


def fit_names(ds,k):
    ids=split(ds,"student",k)["train"]
    size=np.array((200,200) if ds=="neu" else gc.SIZE[::-1])
    bins=defaultdict(list)
    for n in sorted(ids,key=ticket):
        a=ROOT/f"data/{ds}/labels/train"/(Path(n).stem+".txt")
        boxes=np.fromstring(a.read_text("utf-8-sig"),sep=" ").reshape(-1,5)
        wh=boxes[:,3:]*size
        bins[bool((wh.max(1)>=4*wh.min(1)).any())].append(n)
    assert min(len(bins[flag]) for flag in (True,False))>=96
    names=[n for pair in zip(bins[True][:96],bins[False][:96],strict=True) for n in pair]
    assert len(set(names))==192 and set(names)<=set(ids)
    return names


def initial_sources():
    ps=[Path(__file__),DOC,images.MANIFEST,coils.FOLDS,images.LOCK,gc_fit.LOCK,PRE,STEEL,TRANSFER,
        ROOT/"scripts/edge_init.py",ROOT/"scripts/crossfit/folds.py",ROOT/"scripts/crossfit/trial.py",
        ROOT/"scripts/contour_gc/protocol.py",ROOT/"scripts/contour_gc/partition.py",ROOT/"scripts/contour_gc/fold_train.py"]
    for ds in DATA:
        ps.append(ROOT/f"configs/{ds}.yaml")
        for k in range(3):
            ps.extend([source(ds,k),teacher(ds,k)/"record.json",teacher(ds,k)/"membership.json"])
    return signed(ps)


def plan():
    assert not MEM.exists() and not any(run(*t).exists() for t in ORDER)
    assert digest(PRE)==read_json(ROOT/"evidence/baseline.json")["weights"]["weights/yolo11n.pt"]
    images.verify();coils.table(True)
    info={}
    for ds in DATA:
        info[ds]=[]
        for k in range(3):
            p=source(ds,k,True)
            x=split(ds,"student",k)
            y=split(ds,"inner",k)
            assert x["train"]==y["held"] and y["train"]==x["held"]
            info[ds].append(dict(fold=k,outer_parent=digest(p),outer_seed=912+k,inner_seed=1912+k,
                   teacher_and_student=x["train"],held_and_inner=x["held"],fit=fit_names(ds,k)))
            print(ds,k,len(x["train"]),len(y["train"]),flush=True)
    put(MEM,dict(order=ORDER,files=initial_sources(),splits=info,created=timestamp(),training_only=True))
    print(digest(MEM),flush=True)


def verify():
    d=read_json(MEM)
    assert d["files"]==initial_sources() and d["order"]==[list(x) for x in ORDER] and d["training_only"]
    images.verify();coils.table(True)
    for ds in DATA:
        for k,z in enumerate(d["splits"][ds]):
            assert z["fit"]==fit_names(ds,k) and z["outer_parent"]==digest(source(ds,k))
            a=split(ds,"student",k)
            assert a["train"]==z["teacher_and_student"] and a["held"]==z["held_and_inner"]
    return d


if __name__=="__main__":
    assert Path.cwd()==ROOT and __debug__ and sys.dont_write_bytecode
    if sys.argv[1:]==["plan"]: plan()
    elif sys.argv[1:]==["verify"]: print(verify()["created"],flush=True)
    else: raise SystemExit("plan or verify")
