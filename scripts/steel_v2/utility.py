"""Training-only calibration to equal parts detection at IoU .50 and mean localization quality."""
from scripts.steel_v2 import screen as S, common as C
from scripts.metrics import groups,match
from pathlib import Path
import sys,numpy as np
from collections import defaultdict
E=S.E
F=S.F
OUT=C.OUT/"utility"
STORE=C.RUN/"utility"
LOCK=OUT/"lock.json"
RATIOS=(1,2,3,4)
BLEND=S.BLEND
def sources():
    return {**S.sources(),**C.hashes([Path(__file__),C.OUT/"命中质量联合监督.md",S.LOCK,
                    *[S.OUT/f"{ds}.json" for ds in C.CAND]])}

def targets(ds,p,box):
    x,q=S.score_data(ds,p,box)
    g=p["g"]
    shift=F.predict(box,g["sides"]).astype(np.float32).reshape(-1,4).clip(-.15,.15)
    b=E.adjust(g,shift,C.WINDOW[ds])
    t=p["stack"].copy()
    i,j=p["ij"].T
    t[i,j,:4]=b
    y=np.zeros(t.shape[:2],np.float32)
    for n,(f,a) in enumerate(zip(p["y"],t,strict=True)):
        m=int(np.sum(a[:,4]>=E.MIN))
        if not m: continue
        z=dict(f,ious=C.iou(f["truth"],a[:m,:4]),classes=a[:m,5],scores=a[:m,4])
        hits=match(z,groups(f)["all"],S.IOU)>=0
        y[n,:m]=hits[:,0].astype(np.float32)
    return x,(y[i,j]+q)*.5

def fit(ds,data,cache=None):
    folds=sorted(set(k for k,v in data))
    assert len(folds)>=2
    if cache is None:cache={}
    def location(indices):
        key=tuple(indices)
        if key not in cache:cache[key]=S.fit_location([p for (k,v),p in data.items() if k in indices])
        return cache[key]
    a=[];b=[]
    for k in folds:
        box=location([j for j in folds if j!=k])
        for v in S.VIEWS:
            x,y=targets(ds,data[k,v],box)
            a.append(x);b.append(y)
    q=S.fit(np.concatenate(a),np.concatenate(b),False)
    pos=location(folds)
    return {f"{key}_{k}":v for key,p in (("box",pos),("score",q)) for k,v in p.items()}

def screen(ds):
    prior=C.load(S.OUT/f"{ds}.json")
    assert prior["lock"]==C.sha(S.LOCK)
    outputs={n:prior["arms"][n] for n in ("raw","clip")}
    data={(k,v):S.features(ds,k,v,"geometry") for k in range(3) for v in S.VIEWS}
    predicted=defaultdict(list);cache={};labels=[];checks={}
    for k in range(3):
        trees=fit(ds,{key:p for key,p in data.items() if key[0]!=k},cache)
        with np.load(S.STORE/ds/"geometry"/f"hold{k}.npz",allow_pickle=False) as ref:
            assert all(np.array_equal(trees[q],ref[q]) for q in trees if q.startswith("box_"))
        f=STORE/ds/f"hold{k}.npz"
        C.save_np(f,**trees)
        checks[str(k)]=C.sha(f)
        rows,y,_,_=S.read(ds,k,"original",photo=False)
        labels.extend(y)
        for a,t in S.run_batch(ds,rows,None,trees):
            for w in BLEND:
                for q in RATIOS:
                    predicted[w,q].extend(E.apply(a,C.WINDOW[ds],t,q,w))
        print(C.stamp(),ds,k,len(rows),flush=True)
    del data
    for (w,q),b in predicted.items():
        key=f"hit_w{int(w*100)}_r{q}"
        point=S.metrics(ds,labels,b)
        outputs[key]=dict(score=point,method="geometry",blend=w,ratio=q,trees=checks)
        print(ds,key,{k:round(x,3) for k,x in point.items()},flush=True)
    individual=S.select(outputs)
    ok=[k for k,v in outputs.items() if "conditions" in v and all(v["conditions"].values())]
    top=[k for k in ok if outputs[k]["score"]["all"]>=max(outputs[x]["score"]["all"] for x in ok)-.7]
    C.save(OUT/f"{ds}.json",dict(arms=outputs,individual=individual,shortlist=top,training_only=True,lock=C.sha(LOCK)))
    return top,outputs

def choose():
    assert C.load(LOCK)["files"]==sources()
    gc,d=screen("gc10")
    neu,_=screen("neu")
    common=sorted(set(gc).intersection(neu))
    if common:
        high=max(d[n]["score"]["residual"] for n in common)
        pool=[n for n in common if d[n]["score"]["residual"]>=high-.2]
        selected=min(pool,key=lambda n:(d[n]["ratio"],-d[n]["score"]["all"],n))
        result=dict(neu=selected,gc10=selected)
    else:
        result=dict(neu=C.load(S.OUT/"neu.json")["selected"] or C.load(OUT/"neu.json")["individual"],
                    gc10=C.load(OUT/"gc10.json")["individual"])
    C.save(OUT/"selection.json",dict(training_only=True,lock=C.sha(LOCK),common=common,selected=result,
        files=C.hashes([OUT/f"{ds}.json" for ds in C.CAND])))
    print("train selection",result,flush=True)

if __name__=="__main__":
    C.guard()
    if sys.argv[1:]==["lock"]:
        assert C.load(S.OUT/"gc10.json")["selected"] is None
        C.lock(LOCK,[C.ROOT/k for k in sources()],target="0.5*h50 + 0.5*q",blends=BLEND,ratios=RATIOS,training_only=True)
    else:
        assert sys.argv[1:] in (["run"],["verify"])
        if sys.argv[1]=="verify":assert (OUT/"selection.json").exists()
        choose()
