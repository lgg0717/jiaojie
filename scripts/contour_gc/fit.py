"""Fit the frozen calibration on GC10 held-train candidates. Only numerical arrays enter deployment."""
from scripts.contour_gc import candidates as c,prior,protocol as p
from scripts.contour_gc.protocol import (ROOT,RUNS,OUT,REF,DOC,SEEDS,Path,sys,signed,digest,put,read_json,np)
from scripts.crossfit import fusion as training,screen
from scripts.train import timestamp
from models.contour import forest,fusion,tabular,readout
from models.contour.features import apply_rows
from scripts.contour import budget
import time

DEST=RUNS/"contour_gc_fit"
LOCK=OUT/"fit_lock.json"
INDEX=OUT/"fitted.json"


def sources():
    ps=[Path(__file__),REF,DOC,Path(p.__file__),Path(c.__file__),Path(prior.__file__),c.LOCK,
        prior.LOCK,OUT/"priors.json",Path(training.__file__),Path(screen.__file__),Path(budget.__file__),
        ROOT/"scripts/crossfit/axis_screen.py",ROOT/"scripts/crossfit/axis_train.py",
        *[ROOT/f"models/contour/{k}.py" for k in ("features","axis","evidence","fusion","tabular","forest","readout")]]
    for k in range(3):
        c.confirm(k)
        ps.extend([OUT/f"train{k}.json",c.STORE/f"fold{k}.json"])
    for s in SEEDS:
        for mode in prior.at.METHODS:
            f=prior.file(s,mode)
            ps.extend([f,f.parent/"receipt.json"])
    return signed(ps)


def joint_trees(data):
    # Use corrected quality labels from positions estimated without the held fold.
    # This is scripts.crossfit.fusion.fit_joint with GC10 target construction.
    xs=[];ys=[]
    for i in range(3):
        model=training.fit_box({key:v for key,v in data.items() if key[0]!=i})
        for view in c.VIEWS:
            g,t,d,s,rows,y=data[i,view]
            delta=fusion.residual(g,d,s,model)
            box=tabular.adjust(g,delta)
            correct=c.targets(apply_rows(rows,box),y)["quality"]
            use=g["score"]>=.008
            xs.append(fusion.quality_matrix(g,d,s,use,delta));ys.append(correct[use])
    score=training.fit_model(np.concatenate(xs),np.concatenate(ys),False)
    box=training.fit_box(data)
    return {f"{prefix}_{k}":arr for prefix,m in (("box",box),("score",score)) for k,arr in m.items()}


def candidate_trees(data):
    g,t=screen.fitdata(data,-1)
    models=tabular.fit(g,t,photo=False)
    arrays=forest.bundle({k:models[k] for k in ("box","score")})
    for key in ("box","score"):
        keep=(g["score"]>=.02)&(t["overlap"]>=.45) if key=="box" else g["score"]>=.008
        fn=tabular.side_features if key=="box" else tabular.score_features
        matrix=fn(tabular.choose(g,keep),False)
        spec=forest.read(arrays,key)
        np.testing.assert_allclose(forest.predict(spec,matrix),models[key].predict(matrix),atol=1e-12,rtol=0)
    return arrays


def save(name,arrays,net,started):
    f=DEST/(name+".npz")
    trace=f.with_suffix(".json")
    if not f.exists():
        with f.open("xb") as dst: np.savez(dst,**arrays)
    restored=readout.load_trees(f)
    assert restored.keys()==arrays.keys()
    for k in arrays: np.testing.assert_array_equal(restored[k],arrays[k])
    cost=budget.validate(budget.extra(net,restored,photo=net is not None),p.DETECTOR,p.REFERENCE)
    if trace.is_file():
        info=read_json(trace)
        assert info["sha256"]==digest(f) and info["lock"]==digest(LOCK) and info["budget"]==cost
    else:
        put(trace,dict(sha256=digest(f),lock=digest(LOCK),seconds=time.perf_counter()-started,finished=timestamp(),budget=cost))
    print(timestamp(),name,digest(f),cost["reduction"],flush=True)


def verify():
    assert read_json(LOCK)["files"]==sources()
    names=["candidate"]+[f"fusion_{kind}_s{s}" for kind in prior.at.METHODS for s in SEEDS]
    files={}
    for name in names:
        f=DEST/(name+".npz")
        trace=f.with_suffix(".json")
        info=read_json(trace)
        assert info["lock"]==digest(LOCK) and info["sha256"]==digest(f) and min(info["budget"]["reduction"])>=25
        _=readout.load_trees(f)
        files.update(signed([f,trace]))
    assert len(files)==20
    put(INDEX,dict(lock=digest(LOCK),files=files))
    print("checked",digest(INDEX),flush=True)


def fit():
    assert read_json(LOCK)["files"]==sources()
    prior.verify()
    DEST.mkdir(exist_ok=True)
    data={(k,v):c.load(k,v) for k in range(3) for v in c.VIEWS}
    assert sum(len(y) for g,t,rows,y in data.values())==3680
    counts={}
    for (k,v),(g,t,rows,y) in data.items():
        b=(g["score"]>=.02)&(t["overlap"]>=.45)
        q=g["score"]>=.008
        counts[f"{k}_{v}"]=dict(images=len(rows),nms=sum(map(len,rows)),box=int(b.sum()),quality=int(q.sum()),
                                 thin_box=int((b&t["thin"]).sum()),truth=sum(len(f["targets"]) for f in y))
    put(OUT/"fit_counts.json",dict(lock=digest(LOCK),counts=counts))
    for kind in prior.at.METHODS:
        for s in SEEDS:
            started=time.perf_counter()
            net,r=prior.load(s,kind)
            arrays=joint_trees(training.inputs(data,net,kind))
            save(f"fusion_{kind}_s{s}",arrays,net,started)
    started=time.perf_counter()
    save("candidate",candidate_trees(data),None,started)
    verify()


if __name__=="__main__":
    prior.at.ready()
    action=sys.argv[1]
    if action=="lock":
        assert not DEST.exists() and not LOCK.exists()
        prior.verify()
        put(LOCK,dict(files=sources(),created=timestamp(),seeds=SEEDS,modes=prior.at.METHODS,train_only=True,
                      validation=False,candidate_control=True,tree_seed=23))
        print(digest(LOCK),flush=True)
    elif action=="fit": fit()
    elif action=="verify": verify()
    else: raise SystemExit("lock, fit or verify")
