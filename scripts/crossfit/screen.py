"""Diagnostic controls on train only. Never accepts a validation path or detector weight."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",OMP_NUM_THREADS="2")
from pathlib import Path
import sys
import time
import numpy as np
from collections import defaultdict
from scripts.crossfit import folds, samples
from scripts.crossfit.capture import VIEWS, STORE, LOCK
from scripts.status import ROOT, RUNS, digest, read_json
from scripts.metrics import common_errors
from models.contour.features import batch_features, apply_rows, REFINE
from models.contour import tabular as tab

CACHE = RUNS / "cf_train_evidence"
OUT = folds.OUT / "diagnostics"


def feature_hashes():
    paths = [LOCK,Path(samples.__file__),ROOT/"models/contour/features.py",ROOT/"models/contour/evidence.py",
             ROOT/"scripts/metrics.py",Path(__file__)]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def pack(k,view):
    folder = CACHE/f"f{k}_{view}"
    meta = folder/"features.json"
    held = samples.checked(k)
    spec = dict(files=feature_hashes(),capture=digest(STORE/f"fold{k}.json"),view=view,fold=k)
    if meta.exists():
        data = read_json(meta)
        assert data["spec"]==spec
        assert data["sha"]==digest(folder/"evidence.npz")
    else:
        folder.mkdir(parents=True,exist_ok=False)
        start = time.perf_counter()
        obs, labels = samples.load(k,view)
        dets = samples.native(obs)
        geo = batch_features(obs)
        target = samples.targets(dets,labels,REFINE)
        data = {**geo,**target,"native":obs["native"],"count":obs["count"]}
        with (folder/"evidence.npz").open("xb") as f:
            np.savez(f,**data)
        folds.put(meta,dict(spec=spec,sha=digest(folder/"evidence.npz"),seconds=time.perf_counter()-start,
                            detections=int(obs["count"].sum()),instances=sum(len(f["targets"]) for f in labels),
                            thin=int(target["thin"].sum())))
    return folder


def unpack(k,view):
    folder = pack(k,view)
    with np.load(folder/"evidence.npz",allow_pickle=False) as f:
        geo = dict(f)
    target = {n:geo.pop(n) for n in ("quality","overlap","reference","thin")}
    dets = samples.native(geo)
    del geo["native"],geo["count"]
    labels = samples.annotations(samples.checked(k),view=="fliplr")
    return geo,target,dets,labels


def combine(sets):
    return {k:np.concatenate([s[k] for s in sets]) for k in sets[0]}


def fitdata(data, held):
    train = [v for (k,view),v in data.items() if k!=held]
    return combine([v[0] for v in train]),combine([v[1] for v in train])


def alternatives(geo,train):
    yield "native",None,None
    yield "clip",tab.projected(geo,geo["box"]),None
    yield "vote",tab.projected(geo,geo["vote"]),None
    for photo,tag in [(False,"candidate"),(True,"profile")]:
        model = tab.fit(*train,photo=photo)
        q,d = tab.predict(geo,model)
        b,s = tab.adjust(geo,d),tab.blend(geo,q)
        yield tag+"_score",None,s
        yield tag+"_box",b,None
        yield tag+"_both",b,s
        if photo:
            yield tag+"_short",tab.adjust(geo,d,"short"),s
            yield tag+"_long",tab.adjust(geo,d,"long"),s


def evaluate_all(preds,labels,start):
    out = {}
    mr = {}
    for name,parts in preds.items():
        rows = {}
        pred = []
        for i,z in enumerate(parts):
            part = samples.evaluate(z,labels[i])
            rows[str(i)] = samples.report(part)
            pred.extend(z)
        all_frames = samples.evaluate(pred,sum(labels,[]))
        point = samples.report(all_frames,True)
        if name=="native":
            baseline = all_frames
        info = common_errors(baseline,all_frames)
        out[name]=dict(folds=rows,pooled=point,loc=info)
        mr[name] = [round(point[k],3) for k in ("slender","all","slender50","slender75","other_slender")]
        print(name, mr[name],"seconds",round(time.perf_counter()-start,1),flush=True)
    return out


def main():
    assert sys.dont_write_bytecode and __debug__ and Path.cwd()==ROOT
    if len(sys.argv)>1:
        assert sys.argv[1]=="pack"
        for k in map(int,sys.argv[2:]):
            for v in VIEWS: print(pack(k,v),flush=True)
        return
    start = time.perf_counter()
    data = {(k,v):unpack(k,v) for k in range(3) for v in VIEWS}
    preds = defaultdict(list)
    labels = []
    for k in range(3):
        geo,_,dets,y = data[k,"original"]
        train = fitdata(data,k)
        for method,box,score in alternatives(geo,train):
            preds[method].append(apply_rows(dets,box,score))
        labels.append(y)
        del train
        print("training fold held",k,round(time.perf_counter()-start,1),flush=True)
    out = evaluate_all(preds,labels,start)
    folds.put(OUT/"screen.json",dict(scores=out,features=feature_hashes(),tabular=digest(Path(tab.__file__)),
                                    data=[digest(STORE/f"fold{k}.json") for k in range(3)]))


if __name__ == "__main__":
    main()
