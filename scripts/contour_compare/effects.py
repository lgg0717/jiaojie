"""Supplemental source sensitivity, exact grouped AP and fixed operating point. No fitting or threshold selection."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
from pathlib import Path
import sys, gzip, json
import numpy as np
from scripts.status import ROOT,RUNS,read_json,digest
from scripts.metrics import pool,DOMINANT,group_metrics
from scripts.bootstrap import bootstrap_counts,resample_ap,N_BOOT
from scripts.sensitivity import joint

OUT=ROOT/"reports/contour_compare"
PLAN=OUT/"敏感性检查.md"
SEEDS=(42,43,44)


def put(path,obj):
    joint.check_out(path,joint.serial(obj),"write")


def location(ds):
    assert ds in ("neu","gc10")
    return ROOT/"reports"/("contour" if ds=="neu" else "contour_gc")


def records(ds,arm,s,role):
    if arm=="base":
        p=RUNS/f"{ds}_r0_s{s}"/joint.FOLDER[role]/"predictions.json.gz"
        d=read_json(p.parents[1]/"record.json")
        assert d["status"]=="completed" and d[role+"_sha256"]==digest(p.parents[1]/"weights"/f"{role}.pt")
        refs=(read_json(location(ds)/"reference.json")["results"][role]["records"] if ds=="gc10" else
              read_json(ROOT/"reports/protocol/r0_stats.json")["records"])
        logged=next(a for a in refs if a["seed"]==s and a["role"]==role)
        assert digest(p.parent/"metrics.json")==logged["metrics"] and digest(p)==logged["predictions"]
        ref=d[role+"_sha256"]
    else:
        assert arm in ("main","off","r0_main")
        folder=location(ds)/arm if arm!="r0_main" else OUT/ds/"main"
        d=read_json(folder/"decision.json")
        x=next(a for a in d["records"] if a["seed"]==s and a["role"]==role)
        p=RUNS/f"contour_{ds}_{arm}_s{s}"/role/"predictions.json.gz"
        assert digest(p)==x["files"][p.name]
        ref=x["deployment"]
    with gzip.open(p,"rt",encoding="utf-8") as f: r=json.load(f)
    assert r["sha256"]==ref and r["dataset"]==ds and r["seed"]==s
    return r,p


def identity(r):
    return [(f["name"],f["source"],f["truth"],f["targets"],f["shape"]) for f in r["frames"]]


def calculate(r,group,counts):
    a,ids,cls,score,hits=pool(r,group)
    totals=counts@a
    ap=np.zeros_like(totals)
    for c in range(len(r["names"])):
        take=cls==c
        idc=ids[take]
        for col in hits[take].T:
            ok=col!=-2
            ap[:,c]+=resample_ap(col[ok]>=0,idc[ok],totals[:,c],counts)
    ap/=hits.shape[1]
    exact,mat=group_metrics(r,group)
    np.testing.assert_allclose(ap[0],mat.mean(1),rtol=0,atol=1e-10)
    w=(totals>0).astype(float) if group=="all" else totals
    def avg(y):
        den=y.sum(1)
        return 100*np.divide((ap*y).sum(1),den,out=np.full(len(y),np.nan),where=den>0)
    outputs={group:avg(w)}
    assert abs(outputs[group][0]-100*exact["macro_ap" if group=="all" else "weighted_ap"])<1e-8
    if group in ("all","slender"):
        filtered=w.copy()
        filtered[:,r["names"].index(DOMINANT[r["dataset"]])]=0
        outputs[group+"_without_dominant"]=avg(filtered)
        if group=="slender": assert abs(outputs[group+"_without_dominant"][0]-100*exact["without_dominant"])<1e-8
    if group=="slender":
        horizontal=group_metrics(r,"horizontal")[0]
        vertical=group_metrics(r,"vertical")[0]
        assert horizontal["n"]+vertical["n"]==exact["n"]
    point={}
    for j in (0,5):
        pred=(score>=.25)&(hits[:,j]!=-2)
        tp=int((pred&(hits[:,j]>=0)).sum())
        fp=int(pred.sum())-tp
        truth=int(a.sum())
        point[str(50+j*5)]=dict(gt=truth,tp=tp,fp=fp,fn=truth-tp,precision=100*tp/max(1,tp+fp),
                              recall=100*tp/max(1,truth),fp_per_frame=fp/len(a))
        if j==0: assert tp==exact["tp_at_025"]
    return outputs,point


def summary(x,ref,names):
    # x[seed, original + 5000 draws + omitted-source draws]
    def aggregate(a,stream):
        ix=joint.seed_draws(len(a),stream)
        return a[ix,np.arange(1,N_BOOT+1)[:,None]].mean(1)
    b=aggregate(x,1)-aggregate(ref,0)
    d=x.mean(0)-ref.mean(0)
    loo=d[N_BOOT+1:]
    assert len(loo)==len(names) and np.isfinite(loo).all()
    return dict(value=d[0],candidate=x[:,0].mean(),reference=ref[:,0].mean(),joint95=joint.range95(b),
                valid_draws=int(np.isfinite(b).sum()),lowest=float(loo.min()),highest=float(loo.max()),
                lowest_omission=names[loo.argmin()],highest_omission=names[loo.argmax()],
                leave_source_out=dict(zip(names,loo,strict=True)))


def evaluate(ds,role):
    assert ds in ("neu","gc10") and role in ("best","last")
    orig,_=records(ds,"base",42,role)
    names=sorted({f["source"] for f in orig["frames"]})
    omit=np.not_equal.outer(names,[f["source"] for f in orig["frames"]]).astype(np.float64)
    counts=np.concatenate((bootstrap_counts(orig),omit))
    arms=("base","off","main","r0_main")
    collected={};metrics={};paths=[Path(__file__),PLAN,ROOT/"scripts/bootstrap.py",ROOT/"scripts/metrics.py",
                      ROOT/"scripts/sensitivity/joint.py",location(ds)/"main/decision.json",location(ds)/"controls.json"]
    for arm in arms:
        seeds=joint.FIVE if arm=="base" and ds=="neu" else SEEDS
        point=[];items=[]
        for s in seeds:
            r,p=records(ds,arm,s,role);paths.append(p)
            assert identity(r)==identity(orig) and r["names"]==orig["names"]
            sample={};one={}
            for key in ("all","slender","other"):
                values,pos=calculate(r,key,counts)
                sample.update(values);one[key]=pos
            point.append(one);items.append(sample)
            print(ds,role,arm,s,round(sample["slender"][0],3),round(sample["all"][0],3),flush=True)
        collected[arm]={k:np.stack([r[k] for r in items]) for k in items[0]}
        metrics[arm]=dict(seeds=seeds,point=point,mean={
            k:{v:{q:float(np.mean([a[k][v][q] for a in point])) for q in g}
            for v,g in t.items()} for k,t in point[0].items()})
    contrasts={}
    for arm in ("base","off","r0_main"):
        key="main_minus_"+arm
        contrasts[key]={k:summary(v,collected[arm][k],names) for k,v in collected["main"].items()}
        if arm=="base": ref=read_json(location(ds)/"main/decision.json")["results"][role]
        elif arm=="off": ref=read_json(location(ds)/"controls.json")["off"][role]
        else: ref=read_json(OUT/ds/"compact_minus_full.json")["results"][role]
        for k in ("slender","all"):
            z=contrasts[key][k]
            np.testing.assert_allclose([z["value"],*z["joint95"]],[ref[k]["value"],*ref[k]["joint95"]],rtol=0,atol=1e-8)
        print(key,{k:[round(v["value"],3),np.round(v["joint95"],3).tolist()] for k,v in contrasts[key].items()},flush=True)
    put(OUT/ds/f"effects_{role}.json",dict(contrasts=contrasts,metrics=metrics,role=role,dataset=ds,sources=len(names),
        files={q.relative_to(ROOT).as_posix():digest(q) for q in paths}))


if __name__=="__main__":
    assert __debug__ and Path.cwd()==ROOT and sys.dont_write_bytecode
    for role in joint.ROLES: evaluate(sys.argv[1],role)
