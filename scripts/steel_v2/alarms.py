"""Descriptive strata for OOF calibration errors. Inputs are train-only, never development frames."""
from scripts.steel_v2 import common as C
from models.steel_v2 import native as N, priority as P, edges as E
from scripts import metrics as M
from pathlib import Path
import numpy as np, sys

OUT=C.OUT/"alarms"
SCORES=[0,.008,.025,.05,.10,.15,.25,.40,.60,.80,1.01]
RATIOS=[0,2,3,3.5,4,5,6,8,12,1e10]
def assembled(ds):
    files=[Path(__file__),Path(N.__file__),N.SOURCE,N.dest()/"build.json",N.dest()/N.LIB,Path(P.__file__),
           Path(C.__file__),Path(M.__file__),C.OUT/"utility/selection.json",C.OUT/f"utility/{ds}.json",
           C.FOLDS[ds],C.OUT/"命中质量联合监督.md"]
    definition=C.load(C.OUT/f"utility/{ds}.json")["arms"]["hit_w50_r2"]
    assert definition["method"]=="geometry" and all(definition["conditions"].values())
    offsets=[];labels=[];raw=[];positions=[];standard=[];calibrated=[];attributes=[]
    for k in range(3):
        names,obs,file=C.training_obs(ds,k)
        a=[v[:m].copy() for v,m in zip(obs["native"],obs["count"],strict=True)]
        y=C.labels(ds,names)
        model=C.RUN/f"utility/{ds}/hold{k}.npz"
        assert C.sha(model)==definition["trees"][str(k)]
        with np.load(model,allow_pickle=False) as z:kernel=N.Kernel(dict(z))
        files.extend([model,file])
        for t,f in zip(a,y,strict=True):
            window=C.WINDOW[ds]
            updates=kernel.updates(t,window)
            j=len(updates)
            q=np.zeros(len(t),np.float32)
            b=t[:,:4].copy();s=t[:,4].copy()
            q[:j]=updates[:,4]
            if j:
                hw=np.maximum(1.,b[:j,2:]-b[:j,:2])
                b[:j]+=E.SIGN*np.tile(hw,2)*updates[:,:4]
                mix=np.clip((s[:j]-E.MIN)/.042,0.,1.)*.5
                s[:j]=s[:j]**(1.-mix)*(q[:j]**mix)
            b=P.clip(b,window)
            m=P.reorder(t,b,s)
            v=P.reorder(t,b,P.risk(s,P.weight(P.aspect(b)),2.))
            np.testing.assert_array_equal(m,kernel.process(t,window,1.,.5))
            np.testing.assert_array_equal(v,kernel.process(t,window,2.,.5))
            rank=np.argsort(-s,kind="stable")
            offsets.append(k)
            raw.append(t)
            positions.append(P.reorder(t,b,t[:,4]))
            calibrated.append(m);standard.append(v)
            attributes.append(np.column_stack((q,t[:,4]))[rank])
        labels.extend(y)
    return labels,dict(raw=raw,position=positions,calibrated=calibrated,standard=standard),offsets,attributes,files

def describe(ds,y,rows,attrs,folds):
    r=C.record(ds,y,rows)
    idx={f["name"]:i for i,f in enumerate(y)}
    items=[]
    for f in r["frames"]:
        g=M.groups(f)
        hits=M.match(f,g["all"],r["iou_thresholds"])
        thin=M.match(f,g["slender"],r["iou_thresholds"])
        q=np.asarray(f["scores"])
        c=np.asarray(f["classes"])
        ar=P.aspect(f["boxes"])
        keep=c!=len(r["names"])-1
        order=idx[f["name"]]
        latent=np.column_stack((q,c,ar,thin[:,0]>=0,hits[:,0]>=0,(thin>=0).mean(1),(hits>=0).mean(1),
                   np.arange(len(c)),np.full(len(c),folds[order]),attrs[order]))
        items.append(latent[keep])
    a=np.concatenate(items)
    def brief(d):
        return [int(len(d)),int(d[:,4].sum()),int(d[:,3].sum()),round(float(d[:,6].sum()),3),round(float(d[:,5].sum()),3)]
    def by(p):
        return {f"{a:g}-{b:g}":(lambda r:brief(r))(p[(p[:,0]>=a)&(p[:,0]<b)]) for a,b in zip(SCORES,SCORES[1:])}
    def cells(z):
        return {f"{a:g}-{b:g}":by(z[(z[:,2]>=a)&(z[:,2]<b)]) for a,b in zip(RATIOS,RATIOS[1:])}
    out=dict(columns=["total","detected_50","thin_50","mass","thin_mass"],counts=brief(a),cells=cells(a),
       summary={f"{l:g}-{u:g}":brief(a[(a[:,2]>=l)&(a[:,2]<u)&(a[:,0]>=.10)]) for l,u in zip(RATIOS,RATIOS[1:])},
       elongated=by(a[a[:,2]>=4]),nonelongated=by(a[a[:,2]<4]))
    print(ds,"residual candidates",out["counts"],"AR>=4",out["elongated"],"score>=.1",out["summary"],flush=True)
    return out

def run(ds):
    y,groups,folds,a,files=assembled(ds)
    info=describe(ds,y,groups["calibrated"],a,folds)
    points={tag:C.point(C.record(ds,y,rows)) for tag,rows in groups.items()}
    source=C.load(C.OUT/f"utility/{ds}.json")["arms"]["hit_w50_r2"]["score"]
    for m in ("all","slender","recall","residual","residual_recall"):
        assert abs(source[m]-points["standard"][m])<1.e-8
    print(ds,{k:[round(p[v],3) for v in ("all","slender","residual","residual_recall")] for k,p in points.items()},flush=True)
    C.save(OUT/(ds+".json"),dict(training_only=True,files=C.hashes(files+[Path(E.__file__)]),summary=info,metrics=points))

if __name__=="__main__":
    C.guard()
    for d in sys.argv[1:] or ("gc10","neu"):run(d)
