"""Frozen training-only screening and fitting with the original, unexposed fold candidates."""
from scripts.steel_v2 import common as C
from models.steel_v2 import edges as E, priority as P
from models.contour import forest as F
from scripts import metrics as M
from pathlib import Path
import sys,numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from time import perf_counter
from collections import defaultdict
from functools import lru_cache

OUT=C.OUT/"screen"
STORE=C.RUN/"screen"
LOCK=OUT/"lock.json"
METHOD=("geometry","sparse")
BLEND=(.5,.75)
RATIOS=(1,2,4,8)
VIEWS=("original","fliplr")
IOU=np.linspace(.50,.95,10,dtype=np.float32)

def sources():
    files=[Path(x.__file__) for x in (C,E,P,F,M)]+[Path(__file__),C.OUT/"稀疏边界筛查.md",C.OUT/"研究约定.md"]
    for d in C.CAND:
        files+=[C.FOLDS[d],C.OUT/"probe"/f"{d}.json"]
        files.extend(C.CAND[d]/f"fold{i}.json" for i in range(3))
    return C.hashes(files)

def fit(x,y,box):
    assert x.ndim==2 and y.shape==(len(x),) and np.isfinite(x).all() and np.isfinite(y).all()
    m=HistGradientBoostingRegressor(loss="absolute_error" if box else "squared_error",
        learning_rate=.08,max_iter=65 if box else 70,max_leaf_nodes=8 if box else 9,
        min_samples_leaf=55 if box else 40,max_bins=96,l2_regularization=2,early_stopping=False,random_state=23)
    m.fit(x,y)
    z=F.export(m)
    F.validate(z)
    for j in range(0,len(x),8192):
        a=x[j:j+8192]
        np.testing.assert_allclose(F.predict(z,a),m.predict(a),atol=1.e-12,rtol=0)
    return z

@lru_cache(maxsize=14)
def annotated(ds,k,v):
    names=C.load(C.CAND[ds]/f"fold{k}.json")["held"]
    return C.labels(ds,names,v=="fliplr")

def read(ds,k,v,kind="teacher",inner=None,photo=True):
    keys=["native","window","count"]
    if photo:keys.append("image")
    names,b,p=C.training_obs(ds,k,kind,v,keys,inner)
    y=annotated(ds,k,v)
    assert names==[a["name"] for a in y]
    return [x[:m].copy() for x,m in zip(b["native"],b["count"],strict=True)],y,b.get("image"),p

def features(ds,k,v,method,kind="teacher",inner=None):
    a,y,im,p=read(ds,k,v,kind,inner,method=="sparse")
    stack=E.stack(a)
    offsets=[];t=[];quality=[];glist=[]
    for start in range(0,len(y),32):
        x=stack[start:start+32]
        (i,j),g=E.location(x,C.WINDOW[ds],None if im is None else im[start:start+32])
        if g is None:continue
        offsets.append(np.stack([start+i,j],1))
        glist.append(g)
    g={key:np.concatenate([q[key] for q in glist]) for key in glist[0]}
    ij=np.concatenate(offsets)
    pos=np.zeros((len(ij),4),np.float32)
    ok=np.zeros(len(ij),bool)
    for l,(z,f) in enumerate(zip(stack,y,strict=True)):
        if not len(f["truth"]):continue
        left,right=np.searchsorted(ij[:,0],[l,l+1])
        if left==right:continue
        sl=slice(left,right)
        j=ij[sl,1]
        gtcls=np.array(f["targets"])[:,0]
        ov=C.iou(f["truth"],z[j,:4])*(gtcls[:,None]==z[j,5][None])
        ok[sl]=(ov.max(0)>=.45)&(z[j,4]>=.02)
        pos[sl]=(np.array(f["truth"],np.float32)[ov.argmax(0)]-g["box"][sl])*E.SIGN/g["size"][sl]
    return dict(g=g,stack=stack,y=y,ij=ij,ok=ok,pos=pos.clip(-.25,.25),path=p)

def fit_location(parts):
    a=[];b=[]
    for part in parts:
        ok=part["ok"]
        a.append(part["g"]["sides"][np.repeat(ok,4)])
        b.append(part["pos"][ok].ravel())
    return fit(np.concatenate(a),np.concatenate(b),True)

def score_data(ds,p,box):
    g=p["g"]
    adjustment=F.predict(box,g["sides"]).astype(np.float32).reshape(-1,4).clip(-.15,.15)
    b=E.adjust(g,adjustment,C.WINDOW[ds])
    t=p["stack"].copy()
    i,j=p["ij"].T
    t[i,j,:4]=b
    y=np.zeros(t.shape[:2],np.float32)
    for n,(f,a) in enumerate(zip(p["y"],t,strict=True)):
        m=int(np.sum(a[:,4]>=E.MIN))
        if m:
            z=dict(f,ious=C.iou(f["truth"],a[:m,:4]),classes=a[:m,5],scores=a[:m,4])
            y[n,:m]=(M.match(z,M.groups(f)["all"],IOU)>=0).mean(1)
    return E.quality(g,adjustment),y[i,j]

def train(ds,data,cache=None):
    folds=sorted(set(k for k,v in data))
    assert len(folds)>=2
    if cache is None:cache={}
    def position(indices):
        key=tuple(indices)
        if key not in cache:cache[key]=fit_location([p for (k,v),p in data.items() if k in indices])
        return cache[key]
    a=[];b=[]
    for k in folds:
        box=position([j for j in folds if j!=k])
        for v in VIEWS:
            x,y=score_data(ds,data[k,v],box)
            a.append(x);b.append(y)
    q=fit(np.concatenate(a),np.concatenate(b),False)
    pos=position(folds)
    return {f"{key}_{k}":v for key,p in (("box",pos),("score",q)) for k,v in p.items()}

def run_batch(ds,rows,im,trees):
    for start in range(0,len(rows),32):
        a=rows[start:start+32]
        b=im[start:start+32] if im is not None else None
        yield a,E.corrections(a,C.WINDOW[ds],b,trees)

def metrics(ds,y,rows):
    r=C.record(ds,y,rows)
    all_,_=M.group_metrics(r,"all")
    thin,_=M.group_metrics(r,"slender")
    other,_=M.group_metrics(r,"other")
    gt,idx,cls,score,hits=M.pool(r,"slender")
    tp=((score>=.25)&(cls+1<len(r["names"]))&(hits[:,0]>=0)).sum()
    fp=int((score>=.25).sum()-all_["tp_at_025"])
    return dict(all=100*all_["macro_ap"],other=100*other["weighted_ap"],slender=100*thin["weighted_ap"],
        residual=100*thin["without_dominant"],recall=100*all_["r50"],false_per_image=fp/len(y),
        residual_recall=100*tp/gt[:,:-1].sum())

def select(results):
    z=results["raw"]["score"]
    a={n:p for n,p in results.items() if "ratio" in p}
    for name,x in a.items():
        r=x["score"]
        tests=dict(all=r["all"]>=z["all"],other=r["other"]>=z["other"]-.5,
          fpi=r["false_per_image"]<=z["false_per_image"]+.05,recall=r["recall"]>=z["recall"]-6,
          residual_recall=r["residual_recall"]>=z["residual_recall"],
          slender=r["slender"]>z["slender"],residual=r["residual"]>z["residual"])
        results[name]["conditions"]=tests
    valid=[n for n,v in a.items() if all(v["conditions"].values())]
    if not valid:return None
    high=max(a[n]["score"]["all"] for n in valid)
    top=[n for n in valid if a[n]["score"]["all"]>=high-.7]
    residual=max(a[n]["score"]["residual"] for n in top)
    finalists=[n for n in top if a[n]["score"]["residual"]>=residual-.2]
    return min(finalists,key=lambda n:(a[n]["method"]!="geometry",-a[n]["score"]["all"],n))

def run(ds):
    assert ds in C.CAND and C.load(LOCK)["files"]==sources()
    start=perf_counter()
    base=[];labels=[]
    for k in range(3):
        a,y,_,_=read(ds,k,"original",photo=False)
        base.extend(a);labels.extend(y)
    outputs={"raw":dict(score=metrics(ds,labels,base)),
             "clip":dict(score=metrics(ds,labels,[P.process(z,C.WINDOW[ds],1) for z in base]))}
    history=C.load(C.OUT/"probe"/f"{ds}.json")["arms"]
    for n,j in (("raw","0"),("clip","1")):
        ref=history[j]["pooled"]
        assert all(abs(x-ref[k])<1.e-8 for k,x in outputs[n]["score"].items())
    for method in METHOD:
        cache={}
        full={(k,v):features(ds,k,v,method) for k in range(3) for v in VIEWS}
        predicted=defaultdict(list)
        checks={}
        for k in range(3):
            trees=train(ds,{key:p for key,p in full.items() if key[0]!=k},cache)
            f=STORE/ds/method/f"hold{k}.npz"
            C.save_np(f,**trees)
            checks[str(k)]=C.sha(f)
            rows,y,im,_=read(ds,k,"original",photo=method=="sparse")
            for a,t in run_batch(ds,rows,im,trees):
                for w in BLEND:
                    for q in RATIOS:
                        predicted[w,q].extend(E.apply(a,C.WINDOW[ds],t,q,w))
            print(C.stamp(),ds,method,k,"held",len(rows),round(perf_counter()-start,2),flush=True)
        del full
        for (w,q),b in predicted.items():
            key=f"{method}_w{int(w*100)}_r{q}"
            point=metrics(ds,labels,b)
            outputs[key]=dict(score=point,method=method,blend=w,ratio=q,trees=checks)
            print(ds,key,{k:round(x,3) for k,x in point.items()},flush=True)
        del predicted
    selected=select(outputs)
    C.save(OUT/f"{ds}.json",dict(arms=outputs,selected=selected,training_only=True,lock=C.sha(LOCK)))
    print("SELECTED",ds,selected,flush=True)

if __name__=="__main__":
    C.guard()
    if sys.argv[1:]==["lock"]:
        C.lock(LOCK,[C.ROOT/k for k in sources()],variants=METHOD,blends=BLEND,ratios=RATIOS,only_train=True)
    else:
        for d in sys.argv[1:]:run(d)
