"""Fit calibration trees, using a second split for the corrected quality targets."""
from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np
from scripts.crossfit import bank,screen,folds,samples,axis_screen as ax
from scripts.status import digest,read_json,ROOT,RUNS
from scripts.train import timestamp
from models.contour import tabular as tab,forest,fusion
from models.contour.features import apply_rows,REFINE,SIGN,take_axis
from sklearn.ensemble import HistGradientBoostingRegressor


def inputs(data,m,kind):
    result={}
    for key,(g,t,rows,y) in data.items():
        d,s=ax.predictions(g,m,kind)
        result[key]=(g,t,d,s,rows,y)
    return result


def fit_model(x,y,box):
    model=HistGradientBoostingRegressor(loss="absolute_error" if box else "squared_error",
                 learning_rate=.08,max_iter=65 if box else 70,max_leaf_nodes=8 if box else 9,
                 min_samples_leaf=55 if box else 40,max_bins=96,
                 l2_regularization=2,early_stopping=False,random_state=23)
    model.fit(x,y)
    spec=forest.export(model)
    forest.validate(spec)
    np.testing.assert_allclose(forest.predict(spec,x),model.predict(x),atol=1e-12,rtol=0)
    return spec


def fit_box(data):
    x,y=[],[]
    for g,t,d,s,_,_ in data.values():
        ok=(g["score"]>=.02)&(t["overlap"]>=.45)
        gt=t["reference"][ok]
        delta=take_axis((gt-g["box"][ok])*SIGN/g["size"][ok],g["flip"][ok])
        x.append(fusion.side_matrix(g,d,s,ok))
        y.append(delta.clip(-.25,.25).ravel())
    return fit_model(np.concatenate(x),np.concatenate(y),True)


def fit_joint(data):
    folds_used=sorted(set(k for k,v in data))
    assert len(folds_used)>=2
    x,y=[],[]
    # The quality learner sees position adjustments from trees trained on other folds.
    for i in folds_used:
        model=fit_box({key:v for key,v in data.items() if key[0]!=i})
        for view in screen.VIEWS:
            g,t,d,s,rows,labels=data[i,view]
            delta=fusion.residual(g,d,s,model)
            box=tab.adjust(g,delta)
            correct=samples.targets(apply_rows(rows,box),labels,REFINE)["quality"]
            use=g["score"]>=.008
            x.append(fusion.quality_matrix(g,d,s,use,delta))
            y.append(correct[use])
    score=fit_model(np.concatenate(x),np.concatenate(y),False)
    box=fit_box(data)
    return {f"{name}_{k}":a for name,r in (("box",box),("score",score)) for k,a in r.items()}


def versions(data,g,d,s,rows):
    packed=fit_joint(data)
    delta=fusion.residual(g,d,s,forest.read(packed,"box"))
    box=tab.adjust(g,delta)
    q=fusion.confidence(g,d,s,delta,forest.read(packed,"score"))
    score=tab.blend(g,q,.5)
    test=fusion.postprocess(g,d,s,packed,rows)
    for a,b in zip(test,apply_rows(rows,box,score),strict=True):
        np.testing.assert_array_equal(a,b)
    yield "joint",test
    yield "box",apply_rows(rows,box)
    yield "score",apply_rows(rows,scores=score)
    yield "joint75",apply_rows(rows,box,tab.blend(g,q,.75))


def screen_all():
    bank.at.ready()
    start=time.perf_counter()
    data={(k,v):screen.unpack(k,v) for k in range(3) for v in screen.VIEWS}
    preds=defaultdict(list)
    labels=[]
    assert read_json(bank.PLAN)["code"]==bank.sources()
    for k in range(3):
        geo,_,rows,y=data[k,"original"]
        labels.append(y)
        preds["native"].append(rows)
        for kind in bank.at.METHODS:
            m=bank.read(k,kind)
            d,s=ax.predictions(geo,m,kind)
            train=inputs({key:v for key,v in data.items() if key[0]!=k},m,kind)
            for tag,z in versions(train,geo,d,s,rows):
                preds[kind+"_"+tag].append(z)
            print(timestamp(),"held",k,kind,round(time.perf_counter()-start,1),flush=True)
    results=screen.evaluate_all(preds,labels,start)
    folds.put(screen.OUT/"fusion.json",dict(study=digest(Path(__file__)),results=results,
              features=screen.feature_hashes(),train_only=True,prior=digest(bank.PLAN),
              fusion=digest(Path(fusion.__file__))))


if __name__=="__main__":
    screen_all()
