"""GC10 training-only error attribution, with separately fitted priors and trees excluding the held fold."""
from scripts.contour_gc import prior,candidates as c,fit,partition as part
from scripts.contour_gc.protocol import (ROOT,RUNS,OUT,DATA,DOC,Path,sys,read_json,put,digest,signed,yaml,np)
from scripts.crossfit import axis_train as at, fusion as tr, axis_screen as ax
from scripts.train import torch,timestamp
from scripts.metrics import group_metrics,common_errors,localization,groups
from models.contour import tabular as tab,forest,fusion,readout
from models.contour.features import SIGN,wh4,apply_rows
from collections import defaultdict
import time,gzip,json

DIR=RUNS/"contour_gc_screen"
REPORT=OUT/"screen"
LOCK=REPORT/"lock.json"
ARMS=("off","clip","vote","candidate","aligned","transposed","blind","quality","move","short","long")


def inputs():
    return signed([Path(__file__),Path(prior.__file__),Path(c.__file__),Path(fit.__file__),Path(part.__file__),
        Path(at.__file__),Path(tr.__file__),Path(ax.__file__),DOC,DATA,OUT/"训练内诊断预设.md",part.FOLDS,prior.LOCK,
        c.LOCK,ROOT/"scripts/metrics.py",*[c.STORE/f"fold{i}.json" for i in range(3)],
        *[ROOT/f"models/contour/{q}.py" for q in ("axis","evidence","features","forest","fusion","tabular","readout")]])


def save(f,d):
    if f.exists():
        with np.load(f,allow_pickle=False) as x:
            assert set(d)==set(x.files)
            for k,v in d.items(): np.testing.assert_array_equal(x[k],v)
    else:
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.open("xb") as dst: np.savez(dst,**d)


def synthetic():
    a=prior.examples()
    z=part.table()
    folds=np.repeat([v["fold"] for v in z.values()],[6*len(part.read_boxes(n)) for n in z])
    assert len(folds)==len(a["box"])==17088
    return a,folds


def axes(hold,kind,x,idx):
    path=DIR/f"hold{hold}"/f"{kind}_axis.npz"
    receipt=path.with_suffix(".json")
    if receipt.exists():
        z=read_json(receipt)
        assert z["sha256"]==digest(path) and z["lock"]==digest(LOCK)
        return readout.load_axis(path)
    take=idx!=hold
    m,h=at.fit(prior.data_for({k:v[take] for k,v in x.items()},kind))
    data=prior.data_for({k:v[~take] for k,v in x.items()},kind)
    d,s=at.infer(m,data[:3],x["flip"][~take])
    b=x["box"][~take];y=x["ref"][~take]
    new=b+SIGN*wh4(b)*d
    save(path,{k:t.detach().numpy() for k,t in m.state_dict().items()})
    put(receipt,dict(sha256=digest(path),lock=digest(LOCK),hold=hold,kind=kind,initial=at.SEED,loss=h,
        train=int(take.sum()),excluded=int((~take).sum()),original=at.perturb.measure(b,y),
        prediction=at.perturb.measure(new,y)))
    return readout.load_axis(path)


def fit_trees(data):
    ids=sorted({k for k,v in data})
    assert len(ids)==2
    xs=[];ys=[]
    for k in ids:
        trees=tr.fit_box({key:z for key,z in data.items() if key[0]!=k})
        for v in c.VIEWS:
            g,t,d,s,rows,labels=data[k,v]
            shift=fusion.residual(g,d,s,trees)
            y=c.targets(apply_rows(rows,tab.adjust(g,shift)),labels)["quality"]
            ok=g["score"]>=.008
            xs.append(fusion.quality_matrix(g,d,s,ok,shift));ys.append(y[ok])
    score=tr.fit_model(np.concatenate(xs),np.concatenate(ys),False)
    box=tr.fit_box(data)
    return {f"{tag}_{k}":v for tag,item in (("box",box),("score",score)) for k,v in item.items()}


def generate(k,data,x,idx):
    folder=DIR/f"hold{k}"
    folder.mkdir(parents=True,exist_ok=True)
    g,t,rows,labels=data[k,"original"]
    train={a:z for a,z in data.items() if a[0]!=k}
    assert not {l["source"] for l in labels}.intersection(l["source"] for _,_,_,y in train.values() for l in y)
    response={"off":rows,"clip":apply_rows(rows,tab.projected(g,g["box"])),
              "vote":apply_rows(rows,tab.projected(g,g["vote"]))}
    base=fit.candidate_trees(train)
    save(folder/"candidate_trees.npz",base)
    boxes,scores=readout.tree_only(g,base,False,"both",.75)
    response["candidate"]=apply_rows(rows,boxes,scores)
    for kind in at.METHODS:
        model=axes(k,kind,x,idx)
        path=folder/f"{kind}_trees.npz"
        packed=fit_trees(tr.inputs(train,model,kind))
        save(path,packed)
        d,s=ax.predictions(g,model,kind)
        response[kind]=fusion.postprocess(g,d,s,packed,rows,"both",.75)
        if kind=="aligned":
            delta=fusion.residual(g,d,s,forest.read(packed,"box"))
            q=fusion.confidence(g,d,s,delta,forest.read(packed,"score"))
            score=tab.blend(g,q,.75)
            response["quality"]=apply_rows(rows,scores=score)
            response["move"]=apply_rows(rows,tab.adjust(g,delta))
            for axis in ("short","long"): response[axis]=apply_rows(rows,tab.adjust(g,delta,axis),score)
        print(timestamp(),"hold",k,kind,flush=True)
    assert set(response)==set(ARMS)
    return response,labels


def evaluate(rows,labels):
    names=yaml.safe_load(DATA.read_text("utf-8-sig"))["names"]
    if isinstance(names,dict): names=[names[k] for k in range(len(names))]
    run=dict(dataset="gc10",names=names,frames=sorted(c.frames(rows,labels),key=lambda a:a["name"]),
             iou_thresholds=c.IOU.tolist())
    result={k:group_metrics(run,k)[0] for k in ("all","slender","other","vertical","horizontal")}
    obj=result["slender"]
    score=dict(slender=100*obj["weighted_ap"],slender75=100*obj["weighted_ap75"],all=100*result["all"]["macro_ap"],
               no_weld=100*obj["without_dominant"],other=100*result["other"]["weighted_ap"],
               recall_025=100*obj["r50"],welding=100*obj["classes"]["welding_line"]["ap"])
    return run,dict(groups=result,score=score)


def run():
    assert read_json(LOCK)["files"]==inputs()
    x,idx=synthetic()
    data={(k,v):c.load(k,v) for k in range(3) for v in c.VIEWS}
    labels=[]; by_arm=defaultdict(list);folds=[]
    for k in range(3):
        start=time.perf_counter()
        response,y=generate(k,data,x,idx)
        labels.extend(y)
        results={}
        for tag,rows in response.items():
            results[tag]=evaluate(rows,y)[1]["score"]
            by_arm[tag].extend(rows)
        folds.append(results)
        print(timestamp(),k,results["off"],results["aligned"],time.perf_counter()-start,flush=True)
    assert len(labels)==len({y["name"] for y in labels})==1840
    packed={}
    for tag in ARMS:
        r,z=evaluate(by_arm[tag],labels)
        if tag=="off": base=r
        z["errors"]=common_errors(base,r)
        z["delta"]={q:v-packed["off"]["score"][q] for q,v in z["score"].items()} if tag!="off" else {}
        packed[tag]=z
        print(tag,{q:round(v,3) for q,v in z["score"].items()},flush=True)
    assert packed["off"]["groups"]["slender"]["n"]==561
    put(REPORT/"results.json",dict(lock=digest(LOCK),train_only=True,folds=folds,pooled=packed,
         files=signed(sorted(DIR.glob("hold*/*.npz")))))


if __name__=="__main__":
    at.ready()
    if sys.argv[1]=="lock":
        assert not LOCK.exists() and not DIR.exists() and at.SEED==20261225
        put(LOCK,dict(files=inputs(),created=timestamp(),seed=at.SEED,train_only=True,arms=ARMS,folds=[0,1,2]))
        print(digest(LOCK),flush=True)
    elif sys.argv[1]=="run": run()
    else: raise SystemExit("lock or run")
