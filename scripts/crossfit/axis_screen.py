"""Controlled transfer of side regressors to out-of-fold YOLO hits. Training only."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from scripts.crossfit import axis_train as at,screen,folds,perturb,samples
from scripts.status import digest
from models.contour.features import take_axis, SIGN, apply_rows
from models.contour import tabular as tab


def selected(geo,mask,kind):
    return at.inputs(geo["profiles"][mask],geo["box"][mask],geo["window"][mask],geo["flip"][mask],kind)


def training(geo,tgt,kind):
    ok=(geo["score"]>=.03)&(tgt["overlap"]>=.45)
    x=selected(geo,ok,kind)
    ref=tgt["reference"][ok]
    residual=take_axis((ref-geo["box"][ok])*SIGN/geo["size"][ok],geo["flip"][ok])
    return x+(at.torch.from_numpy(residual.clip(-.35,.35)),)


def predictions(geo,m,kind):
    mask=geo["score"]>=.01
    d=np.zeros_like(geo["box"])
    s=np.full_like(geo["box"],.1)
    if mask.any():
        d[mask],s[mask]=at.infer(m,selected(geo,mask,kind),geo["flip"][mask])
    return d,s


def model_for(geo,tgt,x,k,kind):
    # Synthetic pretraining and short real-proposal adaptation. Fixed final epochs in each phase.
    m,_=at.fit(at.synthetic(x,x["fold"]!=k,kind))
    yield "prior",m
    m,_=at.fit(training(geo,tgt,kind),epochs=7,model=m,lr=.001)
    yield "adapt",m


def screen_axis():
    at.ready()
    start=time.perf_counter()
    x=perturb.examples()
    data={(k,v):screen.unpack(k,v) for k in range(3) for v in screen.VIEWS}
    preds=defaultdict(list)
    labels=[]
    for k in range(3):
        geo,_,rows,y=data[k,"original"]
        labels.append(y)
        train=screen.fitdata(data,k)
        q,_=tab.predict(geo,tab.fit(*train,photo=True))
        score=tab.blend(geo,q)
        preds["native"].append(rows)
        preds["clip"].append(apply_rows(rows,tab.projected(geo,geo["box"])))
        for kind in at.METHODS:
            for name,m in model_for(*train,x,k,kind):
                d,s=predictions(geo,m,kind)
                tag=name+"_"+kind
                # Shrink synthetic predictions towards the more precise detector outputs.
                for weight in ((.5,1.) if kind=="aligned" else (.5,)):
                    box=tab.adjust(geo,d*weight)
                    preds[tag+str(weight)].append(apply_rows(rows,box))
                    preds[tag+str(weight)+"_score"].append(apply_rows(rows,box,score))
                    if kind=="aligned" and weight==.5:
                        qs=geo["score"]*np.exp(np.clip((.1-s.mean(-1))*3.,-.5,.5))
                        preds[tag+"_sigma"].append(apply_rows(rows,box,qs.clip(0.,.99999)))
                print(k,tag,round(time.perf_counter()-start,1),flush=True)
        del train
    results=screen.evaluate_all(preds,labels,start)
    folds.put(screen.OUT/"axis_screen.json",dict(code=at.files(),study=digest(Path(__file__)),results=results,
              features=screen.feature_hashes(),train_only=True))


if __name__=="__main__":
    screen_axis()
