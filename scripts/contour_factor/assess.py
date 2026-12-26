"""Collect and compare the complete 2 x 2 x 2 recovery ablation without retraining estimators."""
from scripts.contour_factor import design as D,train as T
from scripts.contour_factor.design import (Path,ROOT,OUT,RUNS,SEEDS,ROLES,DATA,sys,np,torch,put,digest,read_json,
                                           signed,timestamp,hashlib,NEW,CELLS)
from scripts.contour_compare import snapshot as S,study as V,gc_capture
from scripts.contour import metrics
from scripts.sensitivity import joint
from scripts.metrics import summarize
from ultralytics.data import dataset
from unittest.mock import patch
from models.contour.readout import raw
import cv2

LOCK=OUT/"evaluation_lock.json"
STORE=RUNS/"contour_factor_input"
ARMS=("off","main")


def reference(ds):
    return ROOT/"reports"/("contour" if ds=="neu" else "contour_gc")


def sources():
    files=[Path(__file__),Path(D.__file__),Path(T.__file__),D.LOCK,D.DOC,Path(S.__file__),Path(V.__file__),
           Path(gc_capture.__file__),gc_capture.FIX,Path(metrics.__file__),Path(joint.__file__),ROOT/"scripts/metrics.py",
           ROOT/"scripts/bootstrap.py",ROOT/"scripts/evaluate.py",Path(dataset.__file__),ROOT/"scripts/contour/study.py",
           ROOT/"scripts/contour/source.py",ROOT/"scripts/contour/statistics.py"]
    files.extend(ROOT/f"models/contour/{k}.py" for k in ("axis","evidence","features","forest","fusion","readout","tabular"))
    for ds in DATA:
        p=reference(ds)
        files.extend([p/"study_lock.json",p/"main/decision.json",p/"off/decision.json",p/"fitted.json",p/"priors.json",
                      p/"main/secondary.json",p/"off/secondary.json",ROOT/f"configs/{ds}.yaml"])
    return signed(files)


def build(ds,s):
    p=reference(ds)
    spec=read_json(p/"study_lock.json")["arms"]["main"]
    fn,cost,tag=V.build(ds,spec,s)
    assert read_json(p/"main/decision.json")["artifact"][str(s)]==tag
    return fn,cost,tag


def inputs(ds,c,s,role):
    assert c in NEW and role in ROLES
    p=D.path(ds,c,s)
    w=p/f"weights/{role}.pt"
    return p,w,STORE/p.name/role


def checked(ds,c,s,role):
    p,w,d=inputs(ds,c,s,role)
    z=read_json(d/"audit.json")
    assert z["lock"]==digest(LOCK) and z["role"]==role and z["source"]==digest(T.receipt(ds,c,s))
    assert z["weight"]==digest(w)==T.checked(ds,c,s)[role+"_sha256"]
    assert z["files"]==signed([d/f for f in ("native.json.gz","evidence.npz","native_metrics.json")])
    r=S.records(d/"native.json.gz")
    assert r["sha256"]==z["weight"] and r["epoch"]==z["epoch"] and S.identity(r)==S.identity(S.archive(ds,s,role))
    return d,z,r


@torch.inference_mode()
def capture(ds,c,s,role):
    p,w,d=inputs(ds,c,s,role)
    if (d/"audit.json").is_file(): return checked(ds,c,s,role)
    meta=T.checked(ds,c,s)
    args=S.settings(ds,w)
    base=S.archive(ds,s,role)
    assert args==dict(base["arguments"],model=str(w))
    net=S.load_checkpoint(w,device="cpu",fuse=False)[0].float().eval()
    assert getattr(net.model[-1].dfl,"mode","base")==D.mode(c) and net.model[-1].nc==D.NC[ds]
    assert net.yaml["steel_architecture"]==D.arch(c)
    n,ops=S.profile_model(net)
    ops+=51200*int(D.mode(c)=="span")
    assert (n,ops)==D.cost(ds,c) and meta[role+"_sha256"]==digest(w)
    del net
    epoch=meta["selection"] if role=="best" else 60
    d.mkdir(parents=True,exist_ok=False)
    validator=S.Capture(ds,D.mode(c),args=args.copy(),save_dir=d)
    start=timestamp()
    cache=ROOT/f"data/{ds}/labels/{S.NAMES[ds]}.cache"
    before=digest(cache) if cache.is_file() else None
    original=dataset.YOLODataset.cache_labels
    def cache_memory(self,path):
        assert Path(path).resolve()==cache
        z=original(self,path)
        z.setdefault("version",dataset.DATASET_CACHE_VERSION)
        assert z["version"]==dataset.DATASET_CACHE_VERSION
        return z
    with patch("ultralytics.data.dataset.save_dataset_cache_file",side_effect=lambda *a,**kw:None), \
         patch.object(dataset.YOLODataset,"cache_labels",gc_capture.in_memory_version if ds=="gc10" else cache_memory):
        validator(model=str(w))
    assert (digest(cache) if cache.is_file() else None)==before
    r=dict(name=p.name,dataset=ds,seed=s,names=base["names"],mode=D.mode(c),sha256=digest(w),
           role=role,epoch=epoch,arguments=args,iou_thresholds=validator.iouv.tolist(),frames=validator.frames,
           native_ap=validator.metrics.box.all_ap.tolist())
    assert S.identity(r)==S.identity(base) and r["iou_thresholds"]==base["iou_thresholds"]
    z=summarize(r)
    assert z["max_native_ap_error"]<1e-7
    obs={k:np.concatenate(values) for k,values in validator.obs.items()}
    assert all(len(v)==D.SIZES[ds][1] and np.isfinite(v).all() for v in obs.values())
    with (d/"evidence.npz").open("xb") as f: np.savez_compressed(f,**obs)
    S.dump_records(d/"native.json.gz",r)
    put(d/"native_metrics.json",z)
    put(d/"audit.json",dict(lock=digest(LOCK),role=role,weight=digest(w),source=digest(T.receipt(ds,c,s)),
        epoch=epoch,parameters=n,ops=ops,started=start,finished=timestamp(),native_nms_identical=True,cache_unchanged=True,
        files=signed([d/f for f in ("native.json.gz","evidence.npz","native_metrics.json")])))
    print(timestamp(),ds,c,s,role,epoch,digest(w),flush=True)
    return checked(ds,c,s,role)


def evaluate(ds,c,verify):
    arrays={k:{role:[] for role in ROLES} for k in ARMS}
    extra={k:{role:[] for role in ROLES} for k in ARMS}
    logs=[];budgets={}
    for s in SEEDS:
        fn,cost,tag=build(ds,s)
        p,n=D.cost(ds,c)
        budgets[str(s)]=dict(off=[p,n],main=[p+cost["parameters"],n+cost["ops"]])
        for role in ROLES:
            d,info,r=checked(ds,c,s,role)
            with np.load(d/"evidence.npz",allow_pickle=False) as f: obs=dict(f)
            for arm in ARMS:
                pred=raw(obs) if arm=="off" else fn(obs)
                if arm=="off":
                    u,z=metrics.metric_record(r,pred,info["weight"],r["name"])
                    assert z["groups"]==summarize(r)["groups"]==read_json(d/"native_metrics.json")["groups"]
                    assert all(a["boxes"]==b["boxes"] and a["scores"]==b["scores"] and a["classes"]==b["classes"]
                               for a,b in zip(r["frames"],u["frames"],strict=True))
                else:
                    model_id=hashlib.sha256(joint.serial(dict(detector=r["sha256"],artifact=tag,lock=digest(LOCK)))).hexdigest()
                    u,z=metrics.metric_record(r,pred,model_id,r["name"]+"_main")
                    if verify: assert (d/"main.json.gz").is_file() and (d/"main_metrics.json").is_file()
                    S.dump_records(d/"main.json.gz",u)
                    put(d/"main_metrics.json",z)
                curve,absent=metrics.curves(u,z)
                arrays[arm][role].append(curve)
                extra[arm][role].append(dict(z,names=r["names"]))
                print(ds,c,s,role,arm,curve[0].round(4).tolist(),flush=True)
            logs.append(dict(seed=s,role=role,epoch=info["epoch"],weight=r["sha256"],calibration=tag,
                 files=signed([d/"main.json.gz",d/"main_metrics.json",d/"audit.json"])))
    dest=OUT/ds/c
    dest.mkdir(exist_ok=True,parents=True)
    summary={}
    for arm in ARMS:
        summary[arm]={}
        for role in ROLES:
            a=np.stack(arrays[arm][role])
            assert a.shape==(3,5001,2) and np.isfinite(a).all()
            sha=V.write_array(dest/f"{arm}_{role}.npy",a,verify)
            summary[arm][role]=dict(curves=sha,statistics=joint.compare(a),groups=V.extended(extra[arm][role]))
    put(dest/"results.json",dict(lock=digest(LOCK),records=logs,budget=budgets,arms=summary,training_seeds=SEEDS))


def summary(ds):
    files={};curves={};groups={};costs={}
    for c in CELLS:
        if c in NEW:
            p=OUT/ds/c
            d=read_json(p/"results.json")
            assert d["lock"]==digest(LOCK)
            files.update(signed([p/"results.json"]))
        for arm in ARMS:
            name=c+"_"+arm
            curves[name]={};groups[name]={}
            if c in NEW:
                costs[name]=[max(x[arm][i] for x in d["budget"].values()) for i in range(2)]
            else:
                q=reference(ds)/arm
                files.update(signed([q/"decision.json",q/"secondary.json",q/"budget.json"]))
                costs[name]=[max(x["total"][i] for x in read_json(q/"budget.json").values()) for i in range(2)]
            for role in ROLES:
                if c in NEW:
                    f=p/f"{arm}_{role}.npy"
                    assert digest(f)==d["arms"][arm][role]["curves"]
                    curves[name][role]=np.load(f,allow_pickle=False)
                    groups[name][role]=d["arms"][arm][role]["groups"]
                else:
                    curves[name][role]=V.weighted(ds,"flat",arm,role)
                    groups[name][role]=read_json(q/"secondary.json")[role]["candidate"]
    pairs=[(c+"_main",c+"_off") for c in CELLS]
    for a,b in (("compact","dense"),("compact_span","dense_span"),("dense_span","dense"),("compact_span","compact")):
        for arm in ARMS: pairs.append((a+"_"+arm,b+"_"+arm))
    assert len(pairs)==12
    results={name:{role:joint.compare(a) for role,a in rows.items()} for name,rows in curves.items()}
    diffs={a+"_minus_"+b:{role:joint.compare(curves[a][role],curves[b][role]) for role in ROLES} for a,b in pairs}
    put(OUT/ds/"summary.json",dict(files=files,lock=digest(LOCK),costs=costs,summary=results,groups=groups,comparisons=diffs,
        primary_unchanged=True,independent_seed_draws=True))
    for name,z in results.items():
        print(name,[(role,*[round(z[role][k]["value"],4) for k in joint.KEYS]) for role in ROLES],flush=True)


def main():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2);cv2.setNumThreads(1)
    action=sys.argv[1]
    if action=="lock":
        assert not LOCK.exists() and not STORE.exists()
        D.verify()
        for ds in DATA:
            for s in SEEDS: build(ds,s)
            for arm in ARMS:
                for role in ROLES: V.weighted(ds,"flat",arm,role)
        put(LOCK,dict(files=sources(),created=timestamp(),cells=CELLS,arms=ARMS,roles=ROLES,seeds=SEEDS,
                      num_conditions=8,replicates=5000,selection="detector_all_class_map"))
        print(digest(LOCK),flush=True)
        return
    assert action in ("capture","run","verify") and read_json(LOCK)["files"]==sources()
    for ds in sys.argv[2:] or DATA:
        assert ds in DATA
        if action=="capture":
            for part in D.PARTS[ds]: D.split(ds,part)
            for c in NEW:
                for s in SEEDS:
                    for role in ROLES: capture(ds,c,s,role)
        else:
            for c in NEW: evaluate(ds,c,action=="verify")
            summary(ds)


if __name__=="__main__": main()
