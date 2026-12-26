"""Fit only on the two permitted folds. Replay all fixed methods on each outer holdout."""
from scripts.contour_nested import layout as L,capture as C,score
from scripts.contour_nested.layout import (ROOT,OUT,RUNS,DATA,NC,sys,Path,yaml,np,put,signed,digest,read_json,timestamp)
from scripts.contour_gc import diagnostic as D,candidates as A,fit
from scripts.crossfit import bank,axis_train as at,fusion as tr,samples
from models.contour import readout
from models.contour.features import batch_features
from models import contour_rules as rules
from scripts.metrics import groups
import time

LOCK=OUT/"analysis_lock.json"
DEST=RUNS/"contour_nested_readouts"
CONFIG=ROOT/"configs/contour/study.yaml"
ARMS=("teacher","teacher_main","off","main","transposed","blind","candidate","move","quality","clip","span70","template")
SPECS=yaml.safe_load(CONFIG.read_text("utf-8"))["arms"]


def prior_files(ds,k,kind):
    if ds=="neu":
        root=bank.path(k,kind)
        return root/"final.npz",root/"receipt.json"
    p=D.DIR/f"hold{k}"/f"{kind}_axis.npz"
    return p,p.with_suffix(".json")


def prior(ds,k,kind,n=None):
    p,f=prior_files(ds,k,kind)
    a=read_json(f)
    assert len(a["loss"])==15 and a["sha256"]==digest(p)
    if ds=="neu":
        meta=read_json(bank.PLAN)
        assert meta["seed"]==at.SEED and meta["epochs"]==15 and meta["code"]==bank.sources()
        assert n is None or a["training_examples"]==n*6
        return bank.read(k,kind)
    assert a["kind"]==kind and a["hold"]==k and a["initial"]==at.SEED and a["lock"]==digest(D.LOCK)
    assert n is None or a["train"]==n*6
    return readout.load_axis(p)


def sources():
    ps=[L.MEM,L.DOC,C.LOCK,D.LOCK,bank.PLAN,CONFIG,Path(__file__),Path(C.__file__),Path(score.__file__),
        Path(D.__file__),Path(A.__file__),Path(fit.__file__),Path(rules.__file__),Path(L.__file__),
        Path(at.__file__),Path(bank.__file__),Path(tr.__file__),Path(samples.__file__),Path(readout.__file__),
        ROOT/"scripts/metrics.py",ROOT/"scripts/bootstrap.py",ROOT/"scripts/crossfit/screen.py",
        ROOT/"scripts/crossfit/axis_screen.py",L.images.MANIFEST,L.coils.FOLDS,
        *[ROOT/f"models/contour/{q}.py" for q in ("axis","features","fusion","evidence","forest","tabular","transverse")]]
    for ds in DATA:
        ps.append(ROOT/f"configs/{ds}.yaml")
        for k in range(3):
            for kind in at.METHODS:
                ps.extend(prior_files(ds,k,kind))
    return signed(ps)


def labels(ds,names):
    return (samples.annotations if ds=="neu" else D.prior.annotations)(names)


def training(ds,k):
    data={}
    ids=sorted(set(range(3))-{k})
    for j in ids:
        i=3-k-j
        assert i in ids and i!=j
        for v in C.VIEWS:
            obs,y=C.load(ds,"inner",i,j,v)
            geo=batch_features(obs)
            rows=samples.native(obs)
            t=A.targets(rows,y)
            assert all(np.isfinite(x).all() for x in (*geo.values(),*t.values()))
            data[j,v]=geo,t,rows,y
    y=[f for j in ids for f in data[j,"original"][-1]]
    names=sorted(f["name"] for f in y)
    assert names==L.split(ds,"student",k)["train"] and not set(names).intersection(C.partition(ds,k))
    assert sorted(y,key=lambda f:f["name"])==labels(ds,names)
    return data,y


def folder(ds,k): return DEST/ds/f"hold{k}"


def fit_fold(ds,k,refit):
    directory=folder(ds,k)
    f=directory/"fit.json"
    stamp=timestamp()
    if refit or not f.exists():
        start=time.perf_counter()
        data,y=training(ds,k)
        n=sum(len(x["targets"]) for x in y)
        D.save(directory/"candidate.npz",fit.candidate_trees(data))
        for kind in at.METHODS:
            net=prior(ds,k,kind,n)
            trees=D.fit_trees(tr.inputs(data,net,kind))
            D.save(directory/(kind+".npz"),trees)
            print(timestamp(),ds,k,kind,"fit",flush=True)
        info=dict(dataset=ds,hold=k,train_frames=len(y),train_boxes=n,
             images=sorted(f["name"] for f in y),lock=digest(LOCK),inputs=digest(OUT/f"{ds}_capture.json"),
             files=signed(sorted(directory.glob("*.npz"))),template=rules.template(y,NC[ds]))
        if f.exists():
            prev=read_json(f)
            assert prev["seconds"]>0 and {q:v for q,v in prev.items() if q not in ("started","seconds")}==info
        else: put(f,dict(**info,started=stamp,seconds=time.perf_counter()-start))
    a=read_json(f)
    assert a["lock"]==digest(LOCK) and a["inputs"]==digest(OUT/f"{ds}_capture.json")
    assert a["images"]==L.split(ds,"student",k)["train"] and a["hold"]==k and a["dataset"]==ds
    assert a["files"]==signed([directory/(p+".npz") for p in (*at.METHODS,"candidate")])
    return a


def predictions(ds,k,fit_info):
    d=folder(ds,k)
    nets={z:prior(ds,k,z,fit_info["train_boxes"]) for z in at.METHODS}
    trees={z:readout.load_trees(d/(z+".npz")) for z in (*at.METHODS,"candidate")}
    r={}
    raw,y=C.load(ds,"teacher",k,k,"original")
    r["teacher"]=readout.raw(raw)
    r["teacher_main"]=readout.predict(raw,SPECS["main"],nets["aligned"],trees["aligned"])
    del raw
    a,y2=C.load(ds,"student",k,k,"original")
    assert y==y2 and [f["name"] for f in y]==C.partition(ds,k)
    used={}
    for arm in ARMS[2:]:
        if arm in ("span70","template"):
            r[arm],used[arm]=rules.extend(r["off"],a["window"],arm,fit_info["template"])
        else:
            spec=SPECS[arm]
            kind=spec.get("kind",arm)
            r[arm]=readout.predict(a,spec,nets.get(kind),trees.get(kind))
    assert tuple(r)==ARMS
    for arm,rows in r.items():
        origin=r["teacher"] if arm.startswith("teacher") else r["off"]
        for item,base in zip(rows,origin,strict=True):
            assert item.shape==base.shape and np.isfinite(item).all()
            assert (item[:,5]<NC[ds]).all() and (np.diff(item[:,4])<=0).all()
            assert np.array_equal(np.sort(item[:,5]),np.sort(base[:,5]))
    return r,y,used


def model_names(ds):
    z=yaml.safe_load((ROOT/f"configs/{ds}.yaml").read_text("utf-8-sig"))["names"]
    assert len(z)==NC[ds]
    return [z[i] for i in range(NC[ds])]


def run_record(ds,rows,y):
    return dict(dataset=ds,names=model_names(ds),iou_thresholds=A.IOU.tolist(),
                frames=sorted(A.frames(rows,y),key=lambda f:f["name"]))


def save_arrays(path,data):
    D.save(path,data)
    return digest(path)


def analyze(ds,verify):
    assert read_json(LOCK)["files"]==sources() and read_json(C.LOCK)["files"]==C.inputs()
    assert read_json(D.LOCK)["files"]==D.inputs() and ds in DATA
    if verify: assert (OUT/ds/"results.json").is_file()
    C.verify(ds)
    report=OUT/ds
    folds=[];y=[];all_rows={arm:[] for arm in ARMS}
    for k in range(3):
        info=fit_fold(ds,k,verify)
        pred,target,used=predictions(ds,k,info)
        y.extend(target)
        by_arm={}
        for arm,rows in pred.items():
            by_arm[arm]=score.evaluate(run_record(ds,rows,target))[0]
            all_rows[arm].extend(rows)
        folds.append(dict(hold=k,frames=len(target),fit=digest(folder(ds,k)/"fit.json"),
                          extended=used,by_arm=by_arm))
        print(timestamp(),ds,k,{q:round(by_arm[q]["score"]["slender"],3) for q in ARMS[:4]},flush=True)
    names,counts,sizes=score.samples(ds)
    assert sorted(f["name"] for f in y)==names
    assert sum(len(f["targets"]) for f in y)=={"neu":3018,"gc10":2848}[ds]
    assert sum(int(groups(f)["slender"].sum()) for f in y)=={"neu":559,"gc10":561}[ds]
    pooled={};curves={};signatures={}
    for arm in ARMS:
        rows=all_rows.pop(arm)
        r=run_record(ds,rows,y)
        assert [f["name"] for f in r["frames"]]==names
        pred=dict(rows=np.concatenate(rows),counts=np.asarray([len(z) for z in rows],np.int32),
                  names=np.asarray([f["name"] for f in y]))
        signatures[arm]=save_arrays(DEST/ds/f"{arm}_outer.npz",pred)
        pooled[arm],curves[arm]=score.evaluate(r,counts)
        print(timestamp(),ds,arm,{q:round(v,3) for q,v in pooled[arm]["score"].items()},flush=True)
    curve_file=report/"curves.npz"
    curves_sha=save_arrays(curve_file,{f"{arm}_{q}":v for arm,a in curves.items() for q,v in a.items()})
    comparisons={"main_minus_"+arm:score.difference(curves["main"],curves[arm]) for arm in ARMS if arm!="main"}
    for a,b in (("teacher_main","teacher"),("off","teacher"),("span70","off"),("template","off")):
        comparisons[a+"_minus_"+b]=score.difference(curves[a],curves[b])
    put(report/"results.json",dict(dataset=ds,lock=digest(LOCK),capture=digest(OUT/f"{ds}_capture.json"),folds=folds,
        rows=signatures,curves=curves_sha,units_by_fold=sizes,source_bootstrap_seed=score.RANDOM,reps=score.N_BOOT,
        pooled=pooled,comparisons=comparisons,training_only=True,independent_seed_estimate=False))
    print(ds,digest(report/"results.json"),comparisons["main_minus_teacher"],flush=True)


def lock():
    assert not LOCK.exists() and not DEST.exists() and not any(L.run(*x).exists() for x in L.ORDER)
    assert read_json(D.LOCK)["files"]==D.inputs() and read_json(C.LOCK)["files"]==C.inputs()
    assert at.SEED==20261225 and score.RANDOM==20261223 and score.N_BOOT==5000
    assert SPECS["main"]["weight"]==.75 and SPECS["main"]["kind"]=="aligned"
    score.test()
    for ds in DATA:
        for k in range(3):
            n=sum(len(f["targets"]) for f in labels(ds,L.split(ds,"student",k)["train"]))
            for kind in at.METHODS: prior(ds,k,kind,n)
    put(LOCK,dict(files=sources(),arms=ARMS,training_only=True,created=timestamp(),
         reps=score.N_BOOT,seed=score.RANDOM,prior=at.SEED,quality_weight=.75))
    print(digest(LOCK),flush=True)


if __name__=="__main__":
    at.ready()
    if sys.argv[1:]==["lock"]: lock()
    else:
        action,ds=sys.argv[1:]
        assert action in ("run","verify")
        analyze(ds,action=="verify")
