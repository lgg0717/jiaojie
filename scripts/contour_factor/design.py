"""Immutable input checks and fixed matched recovery conditions for the auxiliary ablations."""
from scripts.contour_gc import recover as R,partition as P,protocol as G
from scripts.contour_gc.protocol import ROOT,RUNS,Path,sys,np,yaml,hashlib,read_json,digest,signed,put,SEEDS,ROLES,history
from scripts.contour_nested import layout as L
from scripts.train import torch,timestamp
from scripts.transverse.initialize import pretrained,new_model,verify_model,state_hash,profile_model,read_images
from scripts.contour import source as neu
from ultralytics.utils import DEFAULT_CFG
from models.regression import make_criterion
from models.transverse.loss import Transfer
from copy import deepcopy
import shutil

OUT=ROOT/"reports/contour_factor"
DOC=OUT/"消融预设.md"
PROBE=OUT/"probe.json"
LOCK=OUT/"training_lock.json"
DATA=L.DATA
NEW=("dense","dense_span","compact")
CELLS=NEW+("compact_span",)
ORDER=[(ds,c,s) for ds in DATA for c in NEW for s in SEEDS]
PARTS=dict(neu=("train","val"),gc10=("train","valid"))
SIZES=dict(neu=(1296,144),gc10=(1840,230))
NC=L.NC


def existing(ds,s):
    assert ds in DATA and s in SEEDS
    return RUNS/neu.student(s) if ds=="neu" else R.work(s)


def path(ds,c,s):
    assert ds in DATA and s in SEEDS and c in CELLS
    return existing(ds,s) if c=="compact_span" else RUNS/f"matched_{ds}_{c}_s{s}"


def bank(ds,s):
    return RUNS/f"transverse/initial/tv_neu_ordinary_s{s}" if ds=="neu" else R.bank(s)


def compact(c): return c in ("compact","compact_span")
def mode(c): return "span" if c in ("dense_span","compact_span") else "base"
def arch(c): return "section" if compact(c) else "r0"
def cost(ds,c):
    p,n=L.COST[ds] if compact(c) else L.BASE[ds]
    return p,n+51200*(int(mode(c)=="span")-int(compact(c)))


def init(ds,s):
    directory=bank(ds,s)
    a=read_json(directory/"summary.json")
    f=existing(ds,s)
    orig=read_json(f/"record.json")
    assert orig["status"]=="completed" and orig["spec"]["seed"]==s
    assert orig["spec"]["architecture"]=="section" and orig["spec"]["loss"]=="span"
    assert a["parent"]==f"runs/{ds}_r0_s{s}/weights/best.pt"
    assert digest(ROOT/a["parent"])==a["parent_sha256"]==orig["spec"]["parent_best"]
    assert digest(directory/"initial.pt")==orig["spec"]["pretrained"]
    assert a["initial_state_sha256"]==read_json(f/"transfer.json")["initial_state_sha256"]
    assert (a["parameters"],a["ops"])==cost(ds,"compact") and len(set(a["fit"]))==192
    assert set(a["fit"])<=set(L.table(ds))
    return a


def recipe(ds,s):
    d=yaml.safe_load(R.STEEL.read_text("utf-8-sig"))
    assert read_json(RUNS/f"{ds}_r0_s{s}/record.json")["spec"]["recipe"]==d
    d.update(yaml.safe_load(R.TRANSFER.read_text("utf-8-sig")))
    assert d["epochs"]==60 and d["batch"]==16 and d["val"] and not d["cache"]
    assert d==read_json(existing(ds,s)/"record.json")["spec"]["recipe"]
    return d


def split(ds,part):
    assert part in PARTS[ds]
    if ds=="gc10": return G.split(part)
    folder=ROOT/f"data/neu/images/{part}"
    files=sorted(folder.glob("*.jpg"))
    assert len(files)==SIZES[ds][PARTS[ds].index(part)] and not any(folder.glob("*.npy"))
    items=[]
    for f in files:
        label=ROOT/f"data/neu/labels/{part}"/(f.stem+".txt")
        assert f.resolve()==f and label.resolve()==label
        n=sum(bool(x.strip()) for x in label.read_text("utf-8-sig").splitlines())
        items.append(f"{f.name}:{digest(f)}:{digest(label)}:{n}")
    sha=hashlib.sha256("\n".join(items).encode()).hexdigest()
    assert sha==read_json(ROOT/"evidence/baseline.json")["splits"][ds+"_"+part]["split_manifest_sha256"]
    return files,sha


def subset(ds,d,create):
    assert d.resolve()==d and d.parent==RUNS and d.name.startswith(f"matched_{ds}_")
    if ds=="gc10": return P.private(d,None,create,valid=True)
    root=d/"subset"
    for part in PARTS[ds]:
        files=split(ds,part)[0]
        if part=="train": put(d/"membership.json",dict(train=[p.name for p in files],held=[]))
        for item,ext in (("images",".jpg"),("labels",".txt")):
            dest=root/item/part
            if create: dest.mkdir(parents=True,exist_ok=False)
            names=[q.stem+ext for q in files]
            for name in names:
                src=ROOT/f"data/{ds}"/item/part/name
                copy=dest/name
                if create: shutil.copyfile(src,copy)
                assert copy.resolve()==copy and digest(src)==digest(copy)
            assert sorted(p.name for p in dest.iterdir())==names
    cfg=dict(path=root.as_posix(),train="images/train",val="images/val",
             names=yaml.safe_load((ROOT/"configs/neu.yaml").read_text("utf-8-sig"))["names"])
    p=root/"subset.yaml"
    if create:
        with p.open("x",encoding="utf8") as f: yaml.safe_dump(cfg,f,sort_keys=False)
    assert yaml.safe_load(p.read_text("utf-8"))==cfg
    return p


def restore(ds,c,s):
    a=init(ds,s)
    # Consume exactly the same construction random stream as a projected student.
    net=new_model(NC[ds],True)
    if compact(c):
        src=bank(ds,s)/"initial.pt"
        state=torch.load(src,map_location="cpu",weights_only=True)
        target=a["initial_state_sha256"]
    else:
        with torch.random.fork_rng(devices=[]):
            net=new_model(NC[ds],False)
            parent,src=pretrained(ds,s,"r0",torch.device("cpu"))
            state=parent.state_dict()
        target=a["parent_state"]
    net.load_state_dict(state,strict=True)
    assert state_hash(net)==target and verify_model(net,NC[ds],compact(c))==cost(ds,c)[0]
    assert all(torch.equal(net.state_dict()[k],t) for k,t in state.items())
    return net,dict(initial_state_sha256=target,source=src.relative_to(ROOT).as_posix(),file_sha256=digest(src),
             parameters=cost(ds,c)[0],ops=cost(ds,c)[1],loaded_tensors=len(state),loaded_parameters=cost(ds,c)[0],
             initialized=[],parent=a["parent"],parent_sha256=a["parent_sha256"],teacher_state=a["parent_state"])


def check_ready():
    for ds in DATA:
        folder=ROOT/"reports"/("contour" if ds=="neu" else "contour_gc")
        d=read_json(folder/"decision.json")
        assert d["status"]==ds+"_supported" and d["study"]==digest(folder/"study_lock.json")
        for arm in ("off","main"):
            assert d["signatures"][arm]==digest(folder/arm/"decision.json")


def sources():
    paths=[Path(__file__),OUT/"消融预设.md",ROOT/"scripts/contour_factor/train.py",R.STEEL,R.TRANSFER,
           Path(R.__file__),Path(G.__file__),Path(P.__file__),Path(L.__file__),P.INDEX,P.FOLDS,P.PIXELS,
           L.images.MANIFEST,ROOT/"evidence/baseline.json",R.LOCK]
    paths.extend(ROOT/z for z in ("scripts/transverse/initialize.py","scripts/trace_train.py","scripts/train.py",
        "scripts/guided_train.py","scripts/subspace/diagnose.py","scripts/transverse/verify_events.py",
        "scripts/contour/source.py","scripts/status.py","models/steel.py","models/peer/network.py",
        "models/section/filters.py","models/repay/mean.py","models/exposure/average.py","models/regression.py",
        "models/transverse/loss.py","models/transverse/projection.py"))
    package=ROOT/".venv/Lib/site-packages/ultralytics"
    paths.extend(package/z for z in ("engine/trainer.py","data/augment.py","data/base.py","data/dataset.py",
            "utils/loss.py","utils/torch_utils.py","models/yolo/detect/train.py","models/yolo/detect/val.py","nn/modules/head.py"))
    for ds in DATA:
        p=ROOT/"reports"/("contour" if ds=="neu" else "contour_gc")
        paths.extend([ROOT/f"configs/{ds}.yaml",p/"decision.json",p/"study_lock.json",
                      p/"main/decision.json",p/"off/decision.json"])
        for s in SEEDS:
            paths.extend(bank(ds,s)/q for q in ("summary.json","initial.pt","moments.npz"))
            paths.extend(existing(ds,s)/q for q in ("record.json","transfer.json","weights/best.pt","weights/last.pt"))
            paths.extend(RUNS/f"{ds}_r0_s{s}"/q for q in ("record.json","validation/metrics.json","weights/best.pt"))
    return signed(paths)


def probe():
    assert not PROBE.exists() and not LOCK.exists() and not any(path(*t).exists() for t in ORDER)
    check_ready()
    reports={}
    for ds in DATA:
        for part in PARTS[ds]: split(ds,part)
        for s in SEEDS:
            init(ds,s)
            assert recipe(ds,s)==recipe("neu",42)
            for c in ("dense","compact"): restore(ds,c,s)
        for c in NEW:
            net,a=restore(ds,c,42)
            net.args=deepcopy(DEFAULT_CFG)
            teacher,_=pretrained(ds,42,"r0",torch.device("cuda:0"))
            assert state_hash(teacher)==a["teacher_state"]
            net=net.cuda().train()
            criterion=make_criterion(net,"span") if mode(c)=="span" else net.init_criterion()
            net.criterion=Transfer(criterion,teacher,"full")
            examples=[(ROOT/f"data/{ds}/images/train"/n,None,None) for n in init(ds,42)["fit"][:2]]
            x,y,_=next(read_images(ds,examples,2))
            keep=y[:,:,3]>0
            batch=dict(img=x.cuda(),batch_idx=keep.nonzero()[:,0].float().cuda(),cls=y[keep][:,:1].cuda(),
                       bboxes=(y[keep][:,1:]/640).cuda())
            rows=[]
            for mixed in (False,True):
                net.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=mixed):
                    loss=net(batch)[0].sum()
                loss.backward()
                grads=[v.grad for v in net.parameters() if v.grad is not None]
                assert loss.isfinite() and grads and all(v.isfinite().all() for v in grads)
                assert not teacher.training and not any(v.requires_grad or v.grad is not None for v in teacher.parameters())
                traced=net.criterion.drain()
                assert len(traced["batches"])==1 and np.isfinite(traced["rows"]).all()
                rows.append(dict(bf16=mixed,loss=loss.item(),gradients=len(grads),anchors=len(traced["rows"])))
            assert state_hash(teacher)==a["teacher_state"] and len(rows)==2
            reports[ds+"_"+c]=rows
            print(ds,c,rows,flush=True)
            del teacher,net,grads,loss,criterion
    put(PROBE,dict(files=sources(),checks=reports,created=timestamp(),optimizer_steps=0))


def verify():
    d=read_json(LOCK)
    assert d["files"]==sources()==read_json(PROBE)["files"] and d["probe"]==digest(PROBE)
    assert d["order"]==[list(t) for t in ORDER] and d["epochs"]==60 and d["objective"]=="full"
    check_ready()
    return d


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2)
    if sys.argv[1:]==["probe"]: probe()
    elif sys.argv[1:]==["lock"]:
        assert not LOCK.exists() and not any(path(*t).exists() for t in ORDER)
        assert read_json(PROBE)["files"]==sources()
        put(LOCK,dict(files=sources(),probe=digest(PROBE),order=ORDER,epochs=60,objective="full",created=timestamp(),
                      preexisting="compact_span",selection="all_class_map",readout="epoch_mean",test_access=False))
        verify()
        print(digest(LOCK),flush=True)
    elif sys.argv[1:]==["verify"]: print(verify()["created"],flush=True)
    else: raise SystemExit("probe/lock/verify")
