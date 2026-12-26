"""Reproducible train-only side estimators. Caches only models with a fixed, excluded train fold."""
from pathlib import Path
import sys
from collections import defaultdict
from scripts.crossfit import axis_screen as ax,axis_train as at,screen,folds,perturb
from scripts.status import ROOT,RUNS,digest,read_json
from scripts.train import torch,timestamp
from models.contour import axis,tabular as tab,forest
from models.contour.features import apply_rows
import numpy as np
import time

BANK=RUNS/"cf_axis_models"
PLAN=folds.OUT/"axis_models_lock.json"


def sources():
    paths = [Path(__file__),Path(ax.__file__),Path(forest.__file__)]
    return dict(at.files(),**{str(p.relative_to(ROOT).as_posix()):digest(p) for p in paths})


def path(k,kind):
    assert k in range(3) and kind in at.METHODS
    return BANK/f"exclude{k}_{kind}"


def read(k,kind):
    d=path(k,kind)
    r=read_json(d/"receipt.json")
    assert r["lock"]==digest(PLAN) and r["excluded"]==k and r["method"]==kind
    assert digest(d/"final.npz")==r["sha256"]
    m=axis.AxisEstimator()
    with np.load(d/"final.npz",allow_pickle=False) as f:
        m.load_state_dict({name:torch.from_numpy(t) for name,t in f.items()},strict=True)
    return m.eval()


def train(x,k,kind):
    assert read_json(PLAN)["code"]==sources()
    d=path(k,kind)
    if (d/"receipt.json").is_file():
        read(k,kind)
        return
    start=at.timestamp()
    good=x["fold"]!=k
    m,loss=at.fit(at.synthetic(x,good,kind))
    held=at.synthetic(x,~good,kind)
    delta,_=at.infer(m,held[:3],x["flip"][~good])
    box=x["box"][~good]
    refined=box+at.SIGN*at.wh4(box)*delta
    gt=x["ref"][~good]
    wh=at.wh4(gt)
    thin = wh.max(1)>=4*wh.min(1)-1e-4
    assert int(thin.sum())==[183,191,185][k]*6
    metrics=perturb.measure(refined[thin],gt[thin])
    if k==0:
        prev=read_json(screen.OUT/f"axis_{kind}.json")
        assert prev["result"]["slender"]==metrics and prev["code"]==at.files()
    d.mkdir(parents=True,exist_ok=False)
    with (d/"final.npz").open("xb") as f:
        np.savez(f,**{k:v.detach().cpu().numpy() for k,v in m.state_dict().items()})
    folds.put(d/"receipt.json",dict(started=start,finished=timestamp(),lock=digest(PLAN),excluded=k,method=kind,
              loss=loss,training_examples=int(good.sum()),synthetic_check=metrics,sha256=digest(d/"final.npz")))
    m2=read(k,kind)
    for key,v in m.state_dict().items():
        torch.testing.assert_close(v,m2.state_dict()[key],rtol=0,atol=0)
    print(timestamp(),k,kind,metrics["iou"],flush=True)


def prior():
    if not PLAN.exists():
        assert not BANK.exists()
        folds.put(PLAN,dict(epochs=15,device="cpu",seed=at.SEED,exclusions=[0,1,2],
                            kinds=at.METHODS,code=sources(),time=timestamp(),train_only=True))
    assert read_json(PLAN)["code"]==sources()
    x=perturb.examples()
    for k in range(3):
        for v in at.METHODS:
            train(x,k,v)


def estimators(g,t,k,kind):
    m=read(k,kind)
    yield "prior",m
    m,_=at.fit(ax.training(g,t,kind),epochs=7,model=m,lr=.001)
    yield "adapt",m


def run():
    assert read_json(PLAN)["code"]==sources()
    start=time.perf_counter()
    data={(k,v):screen.unpack(k,v) for k in range(3) for v in screen.VIEWS}
    preds=defaultdict(list)
    labels=[]
    for k in range(3):
        geo,_,rows,y=data[k,"original"]
        labels.append(y)
        g,t=screen.fitdata(data,k)
        tree=tab.fit(g,t,photo=True)
        q,_=tab.predict(geo,tree)
        s=tab.blend(geo,q)
        preds["native"].append(rows)
        preds["clip"].append(apply_rows(rows,tab.projected(geo,geo["box"])))
        parts=forest.bundle({z:tree[z] for z in ("score","box")})
        for name,fn in (("score",tab.score_features),("box",tab.side_features)):
            f=forest.read(parts,name)
            print(k,name,forest.validate(f),flush=True)
            x=fn(tab.choose(geo,geo["score"]>=.01),True)
            np.testing.assert_allclose(forest.predict(f,x),tree[name].predict(x),rtol=0,atol=1e-12)
        for kind in at.METHODS:
            for stage,m in estimators(g,t,k,kind):
                d,sigma=ax.predictions(geo,m,kind)
                tag=stage+"_"+kind
                for weight in ((.5,1.) if kind=="aligned" else (.5,)):
                    box=tab.adjust(geo,d*weight)
                    preds[tag+str(weight)].append(apply_rows(rows,box))
                    preds[tag+str(weight)+"_score"].append(apply_rows(rows,box,s))
                    if kind=="aligned" and weight==.5:
                        qs=geo["score"]*np.exp(np.clip((.1-sigma.mean(-1))*3.,-.5,.5))
                        preds[tag+"_sigma"].append(apply_rows(rows,box,qs.clip(0.,.99999)))
                print(k,tag,round(time.perf_counter()-start,1),flush=True)
        del g,t
    results=screen.evaluate_all(preds,labels,start)
    folds.put(screen.OUT/"axis_screen.json",dict(code=at.files(),study=digest(Path(__file__)),results=results,
              features=screen.feature_hashes(),train_only=True,lock=digest(PLAN)))


if __name__=="__main__":
    at.ready()
    if sys.argv[1:]==["prior"]: prior()
    elif sys.argv[1:]==["run"]: run()
    else: raise SystemExit("expected prior or run")
