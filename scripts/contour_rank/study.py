"""One quality regressor for all annotated boxes plus valid observations from the slender task."""
from scripts.contour_nested import study as N
from scripts.contour_nested.layout import (ROOT,RUNS,sys,Path,DATA,np,read_json,signed,put,digest,timestamp)
from scripts.contour_gc import diagnostic as D,candidates as A
from scripts.crossfit import fusion as T,screen,axis_screen
from scripts.metrics import groups,match
from models.contour import fusion,forest,tabular as tab
from models.contour.features import apply_rows
from sklearn.ensemble import HistGradientBoostingRegressor

OUT=ROOT/"reports/contour_rank"
DOC=OUT/"分组质量预设.md"
DEST=RUNS/"contour_rank"
LOCK=OUT/"fit_lock.json"
ARMS=("all","slender","other","negative")
NEU=screen.OUT/"fusion.json"
GC=D.REPORT/"results.json"


def sources():
    ps=[Path(__file__),DOC,NEU,GC,N.LOCK,Path(N.__file__),Path(N.score.__file__),Path(T.__file__),
        Path(A.__file__),Path(D.__file__),Path(screen.__file__),Path(axis_screen.__file__),
        ROOT/"scripts/metrics.py",ROOT/"scripts/crossfit/samples.py",ROOT/"scripts/contour_gc/prior.py",
        ROOT/"reports/contour_compare/训练候选覆盖检查.md",
        *[ROOT/f"models/contour/{q}.py" for q in ("features","fusion","forest","tabular","readout","axis")]]
    for ds in DATA:
        ps.append(ROOT/f"reports/contour_compare/{ds}_coverage.json")
        for k in range(3):
            ps.extend(N.prior_files(ds,k,"aligned"))
            ps.append((A.STORE if ds=="gc10" else N.C.neu.STORE)/f"fold{k}.json")
            if ds=="neu":
                ps.extend(screen.CACHE/f"f{k}_{view}"/"features.json" for view in A.VIEWS)
    return signed(ps)


def labels(rows,y,mask):
    n,m=mask.shape
    result={key:np.zeros((n,m),dtype=np.float32) for key in ("a","s","v","o","u")}
    for i,f in enumerate(A.frames(rows,y)):
        keep=groups(f)
        for key,pos,valid in (("all","a",None),("slender","s","v"),("other","o","u")):
            h=match(f,keep[key],A.IOU)[:m]
            result[pos][i,:len(h)]=(h>=0).mean(1)
            if valid: result[valid][i,:len(h)]=(h!=-2).mean(1)
    np.testing.assert_array_equal(result["a"],A.targets(rows,y)["quality"])
    return {q:a[mask] for q,a in result.items()}


def target(y,tag):
    a=y["a"]
    if tag=="all": return a,None
    if tag=="negative": return (a+y["s"])*.5,None
    assert tag in ("slender","other")
    b,v=(y["s"],y["v"]) if tag=="slender" else (y["o"],y["u"])
    assert np.all(b<=v) and np.all(v<=1.) and np.all(b>=0.)
    w=1.+v.astype(np.float64)
    t=(a.astype(np.float64)+b)/w
    assert np.all((t>=0)&(t<=1.))
    return t,w/w.mean()


def fit_score(x,y,w):
    if w is None: return T.fit_model(x,y,False)
    m=HistGradientBoostingRegressor(loss="squared_error",learning_rate=.08,max_iter=70,max_leaf_nodes=9,
           min_samples_leaf=40,max_bins=96,l2_regularization=2,early_stopping=False,random_state=23)
    m.fit(x,y,sample_weight=w)
    t=forest.export(m)
    forest.validate(t)
    np.testing.assert_allclose(forest.predict(t,x),m.predict(x),atol=1e-12,rtol=0)
    return t


def fit(data):
    ids=sorted({k for k,v in data})
    assert len(ids)==2
    xs=[];ys=[]
    for k in ids:
        position=T.fit_box({key:g for key,g in data.items() if key[0]!=k})
        for view in A.VIEWS:
            g,_,d,s,rows,y=data[k,view]
            shift=fusion.residual(g,d,s,position)
            adjusted=apply_rows(rows,tab.adjust(g,shift))
            ok=g["score"]>=.008
            xs.append(fusion.quality_matrix(g,d,s,ok,shift))
            ys.append(labels(adjusted,y,ok))
    x=np.concatenate(xs)
    y={k:np.concatenate([z[k] for z in ys]) for k in ys[0]}
    box=T.fit_box(data)
    result={}
    for name in ARMS:
        t,w=target(y,name)
        score=fit_score(x,t,w)
        result[name]={f"{prefix}_{k}":arr for prefix,z in (("box",box),("score",score)) for k,arr in z.items()}
    return result


def reports(ds,k,data):
    net=N.prior(ds,k,"aligned")
    train=T.inputs({key:z for key,z in data.items() if key[0]!=k},net,"aligned")
    trees=fit(train)
    g,_,rows,y=data[k,"original"]
    assert [f["name"] for f in y]==N.C.partition(ds,k)
    assert not {f["name"] for f in y}.intersection(f["name"] for z in train.values() for f in z[-1])
    d,s=axis_screen.predictions(g,net,"aligned")
    output={}
    for name in ARMS:
        D.save(DEST/ds/f"hold{k}"/(name+".npz"),trees[name])
        output[name]=fusion.postprocess(g,d,s,trees[name],rows,"both",.75)
    if ds=="gc10":
        z=N.readout.load_trees(D.DIR/f"hold{k}/aligned_trees.npz")
        for key,v in z.items(): np.testing.assert_array_equal(v,trees["all"][key])
    return output,y


def analyze(ds):
    loader=screen.unpack if ds=="neu" else A.load
    data={(k,v):loader(k,v) for k in range(3) for v in A.VIEWS}
    complete={a:[] for a in ARMS}
    target=[];folds=[]
    for k in range(3):
        outputs,y=reports(ds,k,data)
        target.extend(y)
        report={}
        for a,rows in outputs.items():
            complete[a].extend(rows)
            report[a]=N.score.evaluate(N.run_record(ds,rows,y))[0]["score"]
        folds.append(report)
        if ds=="neu":
            ref=read_json(NEU)["results"]["aligned_joint75"]["folds"][str(k)]
            for q in ("all","slender","slender75"): assert abs(report["all"][q]-ref[q])<1e-8
        else:
            ref=read_json(GC)["folds"][k]["aligned"]
            for q in ("all","slender","slender75"): assert abs(report["all"][q]-ref[q])<1e-8
        print(timestamp(),ds,k,[(a,round(z["slender_without_dominant"],3)) for a,z in report.items()],flush=True)
    del data
    assert sorted(f["name"] for f in target)==sorted(N.L.table(ds))
    result={};changes={}
    for tag in ARMS:
        r=N.run_record(ds,complete[tag],target)
        result[tag]=N.score.evaluate(r)[0]
        x=result[tag]["score"];b=result["all"]["score"]
        changes[tag]={q:v-b[q] for q,v in x.items()}
        print(ds,tag,{q:round(v,3) for q,v in x.items()},flush=True)
    delta=changes["slender"]
    count=sum(v["slender"]["slender_without_dominant"]>v["all"]["slender_without_dominant"] for v in folds)
    allowed=delta["slender"]>0 and delta["slender_without_dominant"]>0 and delta["all"]>=-.2 and count>=2
    put(OUT/(ds+".json"),dict(dataset=ds,lock=digest(LOCK),folds=folds,pooled=result,deltas=changes,
        trees=signed(sorted((DEST/ds).glob("hold*/*.npz"))),positive_nondominant_folds=count,passes_screen=bool(allowed)))
    print(ds,allowed,flush=True)


if __name__=="__main__":
    N.at.ready()
    if sys.argv[1:]==["lock"]:
        assert not LOCK.exists() and not DEST.exists()
        put(LOCK,dict(files=sources(),arms=ARMS,created=timestamp(),train_only=True,primary="slender",weight=.75))
        print(digest(LOCK),flush=True)
    else:
        assert sys.argv[1] in ("run","verify") and read_json(LOCK)["files"]==sources()
        for ds in DATA:
            f=OUT/(ds+".json")
            if sys.argv[1]=="verify" or not f.exists(): analyze(ds)
            assert read_json(f)["lock"]==digest(LOCK)
        allowed=all(read_json(OUT/(ds+".json"))["passes_screen"] for ds in DATA)
        put(OUT/"decision.json",dict(lock=digest(LOCK),status="eligible_for_nested" if allowed else "stop_train_only",
            reports=signed([OUT/(ds+".json") for ds in DATA]),validation_used=False))
        print(read_json(OUT/"decision.json")["status"],flush=True)
