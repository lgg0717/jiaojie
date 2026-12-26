"""Budget for alarm prioritization. Fit scoring parameters on allowed training labels only."""
from scripts.steel_v2 import common as C, alarms as A
from models.steel_v2 import meter as B,priority as P,native as N
from scripts import metrics as M
from pathlib import Path
import numpy as np, sys
DS="gc10"
OUT=C.OUT/"meter"
STORE=C.RUN/"meter"
DOC=C.OUT/"报警预算预设.md"
LOCK=OUT/"screen_lock.json"
RESULT=OUT/"screen.json"
SUMMARY=A.OUT/(DS+".json")
def sources():
    return {**C.load(SUMMARY)["files"],**C.hashes([Path(__file__),Path(B.__file__),SUMMARY,DOC,
             C.OUT/"研究约定.md",C.OUT/"二版比较预设.md",C.OUT/"罕见形状恢复预设.md",C.OUT/"fit/lock.json",
             C.OUT/"confirm/lock.json",C.OUT/"study/flat/gc10/lock.json"])}

def alert(rows):
    return sum(int((a[:,4]>=.25).sum()) for a in rows)

def estimate(y,raw,rows):
    assert len(raw)==len(rows)==len(y)
    z=C.record(DS,y,rows)
    n=np.zeros((10,2),dtype=np.int64)
    ratio=[];matched=[]
    for f in z["frames"]:
        grp=M.groups(f)
        flag=grp["slender"]
        ids=np.asarray(f["targets"]).reshape(-1,5)[:,0].astype(int)
        np.add.at(n,(ids,flag.astype(int)),1)
        pos=M.match(f,grp["all"],[.50])[:,0]
        ok=pos>=0
        if ok.any():
            ratio.extend(P.aspect(f["boxes"][ok]).tolist())
            matched.extend(flag[pos[ok]].tolist())
    x=np.log(np.asarray(ratio,np.float64)/4.)
    label=np.asarray(matched,np.float64)
    assert len(x)==len(label)>0 and np.isfinite(x).all()
    low=2.;high=16.
    for _ in range(40):
        center=(low+high)*.5
        if ((1./(1.+np.exp(-center*x))-label)*x).sum()>0:high=center
        else:low=center
    slope=float((low+high)*.5)
    w=np.sqrt((n[:,0]+1)/(n.sum(1)+2))
    extra=np.concatenate([B.strength(a,slope,w) for a in rows])
    scores=np.concatenate([a[:B.LIMIT,4] for a in rows])
    tail=sum(int((a[B.LIMIT:,4]>=.25).sum()) for a in rows)
    budget=alert(raw)
    def count(i):return int((P.risk(scores,extra,1.+i/64)>=.25).sum())+tail
    low=0;high=15*64
    while low<high:
        center=(low+high+1)//2
        if count(center)<=budget:low=center
        else:high=center-1
    assert low==15*64 or count(low+1)>budget
    spec=dict(slope=slope,weights=w.tolist(),gain=low/64.)
    achieved=alert([B.change(a,spec) for a in rows])
    assert achieved==count(low)
    return dict(spec=spec,n_images=len(y),matched=len(x),thin_hits=int(label.sum()),counts=n,
                calibrated=alert(rows),limit=budget,alerts=achieved,over_at_zero=count(0)>budget,
                limit_reached=low==15*64)

def metrics(y,rows):
    r=C.record(DS,y,rows)
    p=C.point(r)
    n=alert(rows)
    allgroup=M.group_metrics(r,"all")[0]
    other=M.group_metrics(r,"other")[0]
    return dict(p,alerts=n,false_per_image=(n-allgroup["tp_at_025"])/len(y),other=100*other["weighted_ap"])

def screen():
    assert C.load(LOCK)["files"]==sources()
    labels,g,fold,attr,files=A.assembled(DS)
    k=np.asarray(fold)
    predictions=[None]*len(labels)
    fits=[]
    for hold in range(3):
        idx=np.where(k!=hold)[0]
        get=lambda a:[a[i] for i in idx]
        definition=estimate(get(labels),get(g["raw"]),get(g["calibrated"]))
        for j in np.where(k==hold)[0]:predictions[j]=B.change(g["calibrated"][j],definition["spec"])
        fits.append(definition)
        print("train",hold,definition["spec"],"budget",definition["limit"],definition["alerts"],flush=True)
    g["meter"]=predictions
    summary={arm:metrics(labels,rows) for arm,rows in g.items()}
    known=C.load(SUMMARY)["metrics"]
    for a,z in known.items():
        assert all(abs(summary[a][key]-v)<1.e-8 for key,v in z.items())
    raw,ref,new=[summary[a] for a in ("raw","standard","meter")]
    tests=dict(residual=new["residual"]>ref["residual"]+.25,vs_standard=new["all"]>=ref["all"]-1,
        sensitivity=new["residual_recall"]>=ref["residual_recall"],all=new["all"]>=raw["all"],
        slender=new["slender"]>raw["slender"],other=new["other"]>=raw["other"]-1.5,
        fp=new["false_per_image"]<=raw["false_per_image"]+.05,recall=new["recall"]>=raw["recall"]-3)
    accepted=all(tests.values())
    out=STORE/"screen.npz"
    C.save_np(out,rows=np.concatenate(predictions),sizes=np.asarray(list(map(len,predictions))),folds=k,
              names=np.asarray([f["name"] for f in labels]))
    C.save(RESULT,dict(lock=C.sha(LOCK),training_only=True,files=C.hashes([out,*files]),fits=fits,
         points=summary,tests=tests,continue_nested=accepted,status="eligible_for_nested" if accepted else "stop_train_only"))
    print("meter",new,tests,accepted,flush=True)

def track(ds,hold,kind):
    assert ds==DS
    if kind=="inner":
        assert hold in range(3)
        indices=[q for q in range(3) if q!=hold]
    else:
        assert kind=="teacher" and hold is None
        indices=list(range(3))
    names=[];raw=[];files=[]
    for i in indices:
        inner=None if kind=="teacher" else next(j for j in indices if j!=i)
        seq,b,path=C.training_obs(ds,i,kind,inner=inner)
        files.append(path)
        names.extend(seq);raw.extend(v[:m].copy() for v,m in zip(b["native"],b["count"],strict=True))
    assert len(names)==len(set(names))
    return C.labels(ds,names),raw,files

def calibrate(ds,hold):
    assert C.load(RESULT)["continue_nested"]
    y,rows,files=track(ds,hold,"teacher" if hold is None else "inner")
    folder=C.RUN/f"fit/{ds}"/("full" if hold is None else f"exclude{hold}")
    meta=C.load(folder/"fit.json")
    assert meta["excludes"]==hold and meta["training_only"] and meta["lock"]==C.sha(C.OUT/"fit/lock.json")
    p=folder/"hit.npz"
    assert C.sha(p)==meta["trees"]["hit"]
    C.check(meta["files"])
    with np.load(p,allow_pickle=False) as a:kernel=N.Kernel(dict(a))
    calibrated=[kernel.process(t,C.WINDOW[ds],1,.5) for t in rows]
    fit=estimate(y,rows,calibrated)
    token="full" if hold is None else f"exclude{hold}"
    assert len(y)==meta["images"]
    f=STORE/(token+".json")
    C.save(f,dict(excludes=hold,training_only=True,screen=C.sha(RESULT),files=C.hashes([p,folder/"fit.json",*files]),**fit))
    return fit["spec"],f

if __name__=="__main__":
    C.guard()
    task=sys.argv[1]
    if task=="lock":
        assert not (C.OUT/"confirm/gc10.json").exists() and not (C.OUT/"study/flat/gc10/result.json").exists()
        C.lock(LOCK,[C.ROOT/p for p in sources()],training_only=True,dataset=DS,grid_divisor=64,
               full_comparison="ordinary_student",gain_max=15,transition=4,reference_threshold=.25)
    else:
        assert task in ("run","verify")
        if task=="verify":assert RESULT.exists()
        screen()
