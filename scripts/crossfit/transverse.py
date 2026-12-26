"""Training-only comparison of continuous short-axis correction and relative side uncertainty."""
from pathlib import Path
import sys
from collections import defaultdict
import time
from scripts.crossfit import bank,screen,folds,samples
from scripts.status import ROOT,RUNS,digest,read_json
from scripts.train import timestamp
from models.contour import transverse as model
import numpy as np

PLAN=folds.OUT/"transverse_diagnostic_lock.json"
ARMS=dict(short=("aligned","short","survival"),move=("aligned","short","none"),
          quality=("aligned","none","survival"),long=("aligned","long","survival"),
          both=("aligned","both","survival"),transposed=("transposed","short","survival"),
          blind=("blind","short","survival"),geometric=("aligned","short","geometric"))


def code():
    paths=[Path(__file__),Path(model.__file__),folds.OUT/"短向更新补充预设.md",
           folds.OUT/"screen_lock.json",bank.PLAN,screen.STORE/"fold0.json"]
    paths += [bank.path(k,kind)/"receipt.json" for kind in bank.at.METHODS for k in range(3)]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def get(k):
    obs,y=samples.load(k,"original")
    rows=samples.native(obs)
    pred={"native":rows}
    for kind in bank.at.METHODS:
        m=bank.read(k,kind)
        batches=[]
        for begin in range(0,len(rows),24):
            sub={key:v[begin:begin+24] for key,v in obs.items()}
            batches.append(model.evidence(sub,m,kind))
        g=screen.combine([b[0] for b in batches])
        d,s=(np.concatenate([b[i] for b in batches]) for i in (1,2))
        for arm,(v,mode,q) in ARMS.items():
            if v==kind:
                pred[arm]=model.readout(g,d,s,rows,mode,q)
        if kind=="aligned":
            for a,b in zip(rows,model.readout(g,d,s,rows,"none","none"),strict=True):
                np.testing.assert_array_equal(a,b)
    return pred,y


def main():
    bank.at.ready()
    assert read_json(bank.PLAN)["code"]==bank.sources()
    if sys.argv[1:]==["lock"]:
        assert not PLAN.exists() and all(not (screen.STORE/f"fold{k}.json").exists() for k in (1,2))
        folds.put(PLAN,dict(development_fold=0,created=timestamp(),code=code(),arms=ARMS,formal=False))
        print(digest(PLAN))
        return
    assert not sys.argv[1:] and read_json(PLAN)["code"]==code()
    start=time.perf_counter()
    preds=defaultdict(list)
    labels=[]
    for k in range(3):
        pred,y=get(k)
        for arm,value in pred.items():
            preds[arm].append(value)
        labels.append(y)
    results=screen.evaluate_all(preds,labels,start)
    folds.put(screen.OUT/"transverse.json",dict(lock=digest(PLAN),results=results,train_only=True))


if __name__=="__main__":
    main()
