"""Supplementary working point from train-only outer-fold predictions. No AP or weight changes."""
from scripts.contour_compare import effects as E
from scripts.contour_nested import study as nested
from scripts.contour_nested.layout import (ROOT,OUT as NEST,DATA,Path,sys,np,signed,put,read_json,digest,timestamp)
from scripts.metrics import DOMINANT,pool
from scripts.bootstrap import N_BOOT,bootstrap_counts
from scripts.sensitivity import joint

OUT=E.OUT/"operating"
PLAN=E.OUT/"工作阈值预设.md"
LOCK=OUT/"lock.json"
FROZEN=OUT/"fitted.json"
GRID=np.arange(1,251,dtype=np.int32)
GROUPS=("all","slender")
TAGS=("base","off","main")


def inputs():
    return signed([Path(__file__),PLAN,Path(E.__file__),Path(nested.__file__),nested.LOCK,
                   ROOT/"scripts/bootstrap.py",ROOT/"scripts/metrics.py",Path(joint.__file__),
                   ROOT/"reports/contour/验证预设.md",ROOT/"reports/contour_gc/跨库预设.md"])


def source(ds,arm,summary):
    f=nested.DEST/ds/f"{arm}_outer.npz"
    assert digest(f)==summary["rows"][arm]
    with np.load(f,allow_pickle=False) as d:
        ids=d["names"].tolist()
        assert sorted(ids)==sorted(nested.L.table(ds)) and len(set(ids))==len(ids)
        assert ids==[v for k in range(3) for v in nested.C.partition(ds,k)]
        raw=d["rows"]
        assert len(raw)==d["counts"].sum() and raw.shape[1]==6
        rows=np.split(raw,d["counts"].cumsum()[:-1])
    return nested.run_record(ds,rows,nested.labels(ds,ids))


def fit(ds):
    p=NEST/ds/"results.json"
    summary=read_json(p)
    assert summary["training_only"] and summary["lock"]==digest(nested.LOCK)
    thresholds=(GRID/1000.).astype(np.float32)
    results={};ok=np.ones(len(GRID),bool)
    for arm in ("teacher","main"):
        r=source(ds,arm,summary)
        for group in GROUPS:
            a,_,_,confidence,hits=pool(r,group)
            tp=np.sort(confidence[hits[:,0]>=0])
            matched=len(tp)-np.searchsorted(tp,thresholds,side="left")
            assert int(matched[-1])==summary["pooled"][arm]["operating"][group]["50"]["tp"]
            assert (np.diff(matched)<=0).all() and matched[0]<=a.sum()
            if arm=="teacher": results[group]=dict(gt=int(a.sum()),reference=int(matched[-1]))
            else:
                assert results[group]["gt"]==a.sum()
                results[group]["train_tp"]=matched.tolist()
                ok&=matched>=results[group]["reference"]
    chosen=int(GRID[ok][-1]) if ok.any() else 1
    return dict(input=digest(p),per_mille=chosen,threshold=chosen/1000.,feasible=bool(ok.any()),counts=results)


def percentages(a,b):
    return 100*np.divide(a,b,out=np.full(len(b),np.nan),where=b>0)


def metrics(r,draw,thresholds):
    result={name:{} for name in thresholds}
    dominant=r["names"].index(DOMINANT[r["dataset"]])
    for group in GROUPS:
        gt,idx,cls,conf,hits=pool(r,group)
        counts=draw@np.column_stack((gt.sum(1),gt.sum(1)-gt[:,dominant],np.ones(len(gt))))
        def tally(mask):
            return np.bincount(idx[mask],minlength=len(gt))
        for j in (0,5):
            for name,t in thresholds.items():
                select=(conf>=np.float32(t))&(hits[:,j]!=-2)
                found=select&(hits[:,j]>=0)
                tp,fp,sub=(draw@np.stack([tally(found),tally(select&~found),tally(found&(cls!=dominant))],1)).T
                key=group+"_"+str(50+5*j)
                result[name][key]={"precision":percentages(tp,tp+fp),"recall":percentages(tp,counts[:,0]),
                    "recall_without_dominant":percentages(sub,counts[:,1]),"fp_per_frame":fp/counts[:,2],
                    "tp":tp,"fp":fp,"fn":counts[:,0]-tp}
    return result


def report(values,reference):
    def both(a,side):
        ix=joint.seed_draws(len(a),side)
        return a[ix,np.arange(1,N_BOOT+1)[:,None]].mean(1)
    output={}
    for group,m in values[0].items():
        output[group]={}
        for key in m:
            a=np.stack([p[group][key] for p in values])
            b=np.stack([p[group][key] for p in reference])
            point=a[:,0].mean()
            z=dict(mean=float(point),per_seed=a[:,0].tolist(),delta=float(point-b[:,0].mean()))
            if key not in ("tp","fp","fn") and values is not reference:
                diff=both(a,1)-both(b,0)
                z.update(joint95=joint.range95(diff),valid_draws=int(np.isfinite(diff).sum()))
            output[group][key]=z
    return output


def evaluate(ds,role):
    info=read_json(FROZEN)
    assert info["lock"]==digest(LOCK) and info["train_only"]
    working=info[ds]["threshold"]
    thresholds=dict(original=.25,estimated=working)
    base,_=E.records(ds,"base",42,role)
    draw=bootstrap_counts(base)
    checks=E.OUT/ds/f"effects_{role}.json"
    records=read_json(checks)
    files=[checks];items={}
    for tag in TAGS:
        expected=records["metrics"][tag]
        assert expected["seeds"]==list(joint.FIVE if ds=="neu" and tag=="base" else E.SEEDS)
        for i,s in enumerate(expected["seeds"]):
            r,p=E.records(ds,tag,s,role)
            assert E.identity(r)==E.identity(base)
            files.append(p)
            a=metrics(r,draw,thresholds)
            for name,groups in a.items():
                items.setdefault(tag+"_"+name,[]).append(groups)
            for q,v in a["original"].items():
                g,j=q.split("_")
                for key,x in v.items():
                    if key!="recall_without_dominant":
                        assert abs(x[0]-expected["point"][i][g][j][key])<1e-9
    result={k:report(v,items["base_original"]) for k,v in items.items()}
    put(OUT/ds/f"{role}.json",dict(files=signed(files),frozen=digest(FROZEN),original=.25,estimated=working,
         dataset=ds,role=role,groups=result,replicates=N_BOOT,comparison="base_original"))
    print(ds,role,working,[(q,round(a["all_50"]["recall"]["mean"],2),round(a["all_50"]["fp_per_frame"]["mean"],3)) for q,a in result.items()],flush=True)


def main():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    action=sys.argv[1]
    if action=="lock":
        assert not OUT.exists() and all(not (NEST/ds/"results.json").exists() for ds in DATA)
        put(LOCK,dict(files=inputs(),created=timestamp(),reference=.25,grid=GRID.tolist(),groups=GROUPS))
        print(digest(LOCK),flush=True)
        return
    assert read_json(LOCK)["files"]==inputs() and action in ("fit","run","verify")
    if action in ("fit","verify"):
        if action=="verify": assert FROZEN.is_file()
        put(FROZEN,dict(lock=digest(LOCK),train_only=True,grid_per_mille=GRID.tolist(),**{ds:fit(ds) for ds in DATA}))
        print(digest(FROZEN),{ds:read_json(FROZEN)[ds]["threshold"] for ds in DATA},flush=True)
    if action in ("run","verify"):
        for ds in DATA:
            for role in joint.ROLES: evaluate(ds,role)


if __name__=="__main__": main()
