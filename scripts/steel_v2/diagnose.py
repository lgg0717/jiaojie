"""Train-set only characterization of missed slender targets and error sources."""
from scripts.steel_v2 import common as C
from models.steel_v2 import priority as P
from scripts.metrics import group_metrics, groups, match, pool
from pathlib import Path
import numpy as np

OUT=C.OUT/"probe"
RATIOS=[1,2,4,8,16,32,64]

def characterize(r):
    classes=r["names"]
    byclass=[[] for _ in classes]
    ratios=[]
    for f in r["frames"]:
        slender=groups(f)["slender"]
        cls=np.array(f["classes"])
        for i,t in enumerate(f["targets"]):
            c=int(t[0])
            ok=cls==c
            ids=np.flatnonzero(ok & (f["ious"][i]>=.50))
            y=ids[0] if len(ids) else None
            ar=0 if y is None else float(P.aspect(f["boxes"][y]))
            s=0 if y is None else float(f["scores"][y])
            byclass[c].append([int(slender[i]),ar,s,float(t[3]>t[4])])
            if c+1!=len(classes):ratios.append(byclass[c][-1])
    out={}
    for name,rows in zip(classes+["without_dominant"],byclass+[ratios],strict=True):
        g=np.array(rows)
        thin=g[:,0]>0
        out[name]=dict(total=len(g),positive=thin.sum(),horizontal=np.sum(thin&g[:,3].astype(bool)),
           has_50=(g[thin,2]>0).sum(),above_025=(g[thin,2]>=.25).sum(),predicted_ar_hist=np.histogram(
              g[thin&(g[:,2]>0),1],bins=[1,2,3,4,6,1.e8])[0].tolist(),
           not_slender_ar_hist=np.histogram(g[(~thin)&(g[:,2]>0),1],bins=[1,2,3,4,6,1.e8])[0].tolist())
    return out

def run(ds):
    paths=[Path(__file__),Path(P.__file__),Path(C.__file__),C.FOLDS[ds],C.ROOT/"scripts/metrics.py",C.OUT/"研究约定.md"]
    y=[];a=[];fold=[]
    for k in range(3):
        names,obs,p=C.training_obs(ds,k)
        paths.append(p)
        y.extend(C.labels(ds,names))
        a.extend([v[:m] for v,m in zip(obs["native"],obs["count"],strict=True)])
        fold.extend([k]*len(names))
    assert len(a)==len({t["name"] for t in y})=={"neu":1296,"gc10":1840}[ds]
    fold=np.array(fold)
    out={}
    for n in [0]+RATIOS:
        b=a if n==0 else [P.process(v,C.WINDOW[ds],n) for v in a]
        r=C.record(ds,y,b)
        if not n:
            info=characterize(r)
            print(ds,info["without_dominant"],flush=True)
        pt=C.point(r)
        pt["other"]=100*group_metrics(r,"other")[0]["weighted_ap"]
        g=pool(r,"all")
        fp=((g[-1][:,0]==-1)&(g[-2]>=.25)).sum()
        pt["false_per_image"]=float(fp)/len(y)
        out[str(n)]=dict(pooled=pt)
        print(ds,n,{k:round(v,3) for k,v in pt.items()},flush=True)
    ref=out["0"]["pooled"]
    if ds=="gc10":
        assert info["without_dominant"]["positive"]==152
        assert abs(ref["residual"]-2.238)<.001 and abs(ref["all"]-24.886)<.001
    C.save(OUT/f"{ds}.json",dict(coverage=info,arms=out,files=C.hashes(paths),training_only=True))

if __name__=="__main__":
    C.guard()
    for ds in ("gc10","neu"):run(ds)
