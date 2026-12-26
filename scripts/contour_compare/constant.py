"""Keep corrected-box quality training exactly matched while removing specific inputs."""
from scripts.contour_compare import snapshot as S,study as V
from scripts.contour_compare.snapshot import (SEEDS,ROLES,ROOT,RUNS,Path,sys,np,digest,signed,read_json,put,
                                              torch,timestamp,joint)
from scripts.contour_gc import fit as learner,diagnostic as D,candidates as A
from scripts.contour_nested import layout as L,capture as C
from scripts.contour import metrics,budget
from scripts.contour_factor.design import check_ready
from models import contour_constants as H
from models.contour import readout
import hashlib,time,cv2

OUT=S.OUT/"constant"
DOC=S.OUT/"质量监督匹配对照.md"
LOCK=OUT/"lock.json"
DATA=("neu","gc10")
DEST=RUNS/"contour_constant"


def location(ds): return V.original.OUT if ds=="neu" else V.gc.OUT


def input_dir(ds,s,role):
    if ds=="neu": return RUNS/f"contour_source/xr_neu_flat_s{s}"/role
    return S.STORE/S.name(ds,"flat",s)/role


def sources():
    paths=[DOC,Path(__file__),Path(H.__file__),Path(V.__file__),Path(S.__file__),Path(learner.__file__),
           Path(A.__file__),Path(D.__file__),Path(C.__file__),Path(L.__file__),Path(metrics.__file__),
           Path(joint.__file__),Path(budget.__file__),ROOT/"scripts/contour_factor/design.py",
           ROOT/"scripts/crossfit/fusion.py",ROOT/"scripts/crossfit/samples.py",ROOT/"scripts/contour_gc/prior.py",
           ROOT/"scripts/metrics.py",ROOT/"scripts/bootstrap.py",ROOT/"scripts/contour/statistics.py",
           *[ROOT/f"models/contour/{q}.py" for q in ("features","readout","tabular","forest","fusion","evidence")]]
    for ds in DATA:
        p=location(ds)
        paths.extend([p/"decision.json",p/"study_lock.json",p/"main/decision.json",p/"candidate/decision.json",
                      p/"blind/decision.json",p/"off/decision.json",ROOT/f"configs/{ds}.yaml"])
        for k in range(3):
            store=C.neu.STORE if ds=="neu" else A.STORE
            paths.append(store/f"fold{k}.json")
        for s in SEEDS:
            for role in ROLES: paths.append(input_dir(ds,s,role)/"audit.json")
    return signed(paths)


def verify_lock():
    check_ready()
    assert read_json(LOCK)["files"]==sources()


def raw(ds,k,v):
    directory=C.neu.STORE if ds=="neu" else A.STORE
    info=read_json(directory/f"fold{k}.json")
    p=directory/f"fold{k}_{v}.npz"
    assert info["outputs"][v]==digest(p) and info["held"]==C.partition(ds,k)
    assert info["weight"]==digest(L.source(ds,k))
    with np.load(p,allow_pickle=False) as ar: obs={q:ar[q] for q in ar.files if q!="image"}
    y=(C.samples.annotations if ds=="neu" else C.prior.annotations)(info["held"],v=="fliplr")
    rows=[a.copy() for a in readout.raw(obs)]
    g={q:a.copy() for q,a in H.feat.batch_features(obs,image=False).items()}
    return g,A.targets(rows,y),rows,y


def fit(ds,refit=False):
    verify_lock()
    f=OUT/ds/"fit.json"
    if f.exists() and not refit:
        return check_fit(ds)
    data={(k,v):raw(ds,k,v) for k in range(3) for v in A.VIEWS}
    records={}
    for arm in H.ARMS:
        start=time.perf_counter()
        train={}
        for key,(g,t,rows,y) in data.items():
            h,d,s=H.control(g,L.NC[ds],arm)
            train[key]=h,t,d,s,rows,y
        trees=learner.joint_trees(train)
        p=DEST/ds/(arm+".npz")
        D.save(p,trees)
        stored=readout.load_trees(p)
        cost=budget.validate(budget.extra(None,stored,photo=False),L.COST[ds],L.BASE[ds])
        records[arm]=dict(cost=cost,sha256=digest(p))
        print(timestamp(),ds,arm,digest(p),round(time.perf_counter()-start,2),flush=True)
    put(f,dict(lock=digest(LOCK),dataset=ds,train_only=True,arms=records))
    return check_fit(ds)


def check_fit(ds):
    f=OUT/ds/"fit.json"
    z=read_json(f)
    assert z["lock"]==digest(LOCK) and z["dataset"]==ds and z["train_only"]
    for arm in H.ARMS:
        p=DEST/ds/(arm+".npz")
        assert z["arms"][arm]["sha256"]==digest(p)
    return z


def evaluate(ds,arm,verify):
    assert arm in H.ARMS
    f=check_fit(ds)
    tree_id=f["arms"][arm]["sha256"]
    trees=readout.load_trees(DEST/ds/(arm+".npz"))
    q=OUT/ds/arm
    q.mkdir(parents=True,exist_ok=True)
    values={role:[] for role in ROLES};summary={role:[] for role in ROLES};logs=[]
    for s in SEEDS:
        for role in ROLES:
            folder=input_dir(ds,s,role)
            a=read_json(folder/"audit.json")
            for p,sha in a["files"].items(): assert sha==digest(folder/p)
            r=S.records(folder/"predictions.json.gz")
            assert r["sha256"]==a["weight"] and r["dataset"]==ds and r["seed"]==s
            with np.load(folder/"evidence.npz",allow_pickle=False) as ar:
                obs={k:ar[k] for k in ar.files if k!="image"}
            for u,frame in zip(readout.raw(obs),r["frames"],strict=True):
                np.testing.assert_array_equal(u[:,:4],np.asarray(frame["boxes"]).reshape(-1,4))
                np.testing.assert_array_equal(u[:,4],frame["scores"])
                np.testing.assert_array_equal(u[:,5],frame["classes"])
            result=H.infer(obs,arm,trees)
            model_id=hashlib.sha256(joint.serial([arm,r["sha256"],tree_id,digest(LOCK)])).hexdigest()
            record,z=metrics.metric_record(r,result,model_id,r["name"]+"_"+arm)
            curve,absent=metrics.curves(record,z)
            dest=DEST/ds/arm/f"s{s}"/role
            if verify: assert (dest/"predictions.json.gz").exists() and (dest/"metrics.json").exists()
            dest.mkdir(parents=True,exist_ok=True)
            S.dump_records(dest/"predictions.json.gz",record)
            put(dest/"metrics.json",z)
            logs.append(dict(seed=s,role=role,weight=r["sha256"],model=model_id,absent=absent,
                       files=signed([folder/"audit.json",dest/"metrics.json",dest/"predictions.json.gz"])))
            values[role].append(curve);summary[role].append(dict(z,names=r["names"]))
            print(ds,arm,s,role,curve[0].round(4).tolist(),flush=True)
    curves={role:V.write_array(q/(role+".npy"),np.stack(items),verify) for role,items in values.items()}
    put(q/"results.json",dict(logs=logs,dataset=ds,arm=arm,fit=digest(OUT/ds/"fit.json"),curves=curves,
                             groups={role:V.extended(summary[role]) for role in ROLES}))


def summarize(ds):
    reads={};stats={}
    for arm in H.ARMS+("off","main","candidate","blind"):
        reads[arm]={};stats[arm]={}
        for role in ROLES:
            if arm not in H.ARMS: x=V.weighted(ds,"flat",arm,role)
            else:
                f=OUT/ds/arm/(role+".npy")
                assert read_json(f.parent/"results.json")["curves"][role]==digest(f)
                x=np.load(f,allow_pickle=False)
            assert x.shape==(3,5001,2)
            reads[arm][role]=x;stats[arm][role]=joint.compare(x)
    pairs=[("main",k) for k in H.ARMS]+[("constant","anonymous"),("anonymous","interior"),
          ("constant","candidate"),("blind","constant"),("constant","off")]
    delta={a+"_minus_"+b:{r:joint.compare(reads[a][r],reads[b][r]) for r in ROLES} for a,b in pairs}
    put(OUT/ds/"summary.json",dict(lock=digest(LOCK),dataset=ds,statistics=stats,comparisons=delta,
        files=signed([OUT/ds/a/"results.json" for a in H.ARMS])))
    print(ds,[(name,round(z["best"]["slender"]["value"],3)) for name,z in delta.items()],flush=True)


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if sys.argv[1:]==["lock"]:
        check_ready()
        assert not LOCK.exists() and not DEST.exists()
        put(LOCK,dict(files=sources(),created=timestamp(),arms=H.ARMS,roles=ROLES,seeds=SEEDS,train_only_fit=True))
        print(digest(LOCK),flush=True)
    else:
        action=sys.argv[1]
        assert action in ("fit","run","verify")
        verify_lock()
        for ds in sys.argv[2:] or DATA:
            assert ds in DATA
            if action in ("fit","verify"): fit(ds,action=="verify")
            if action in ("run","verify"):
                for arm in H.ARMS: evaluate(ds,arm,action=="verify")
                summarize(ds)
