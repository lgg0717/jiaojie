"""Crossed resampling of whole validation sources and independent seed sets."""
import gzip,json,os
from functools import lru_cache
from pathlib import Path
from statistics import stdev
import numpy as np
from scripts.bootstrap import bootstrap_counts, paired_curves, N_BOOT, SEED
from scripts.metrics import summarize, load_run
from scripts.mechanism import identity
from scripts.sensitivity.r0_mean import ROOT,RUNS,sha,js,FIVE,SEEDS

DRAW=20261222
KEYS=("slender","all")
ROLES=("best","last")
FOLDER={"best":"validation","last":"last_validation"}
assert N_BOOT==5000 and SEED==20261214

def serial(d):return json.dumps(d,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b"\n"
def check_out(path,value,mode):
    if mode=="preview":return
    if mode=="verify" or path.exists():
        assert path.read_bytes()==value,path
    else:
        assert mode=="write"
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as dst:dst.write(value)

@lru_cache(maxsize=2)
def anchor(ds):
    assert ds in ("neu","gc10")
    r=load_run(f"{ds}_r0_s42")
    return r,bootstrap_counts(r)

def measure(n,role,full=True):
    assert role in ROLES and n==Path(n).name and n.endswith(tuple('_s'+str(k)for k in FIVE))
    f=RUNS/n
    meta=js(f/"record.json");spec=meta["spec"]
    ds=spec["dataset"]
    orig,counts=anchor(ds)
    assert meta["status"]=="completed" and spec["seed"]==int(n[-2:])
    d=f/FOLDER[role]
    pred=d/"predictions.json.gz"
    with gzip.open(pred,"rt",encoding="utf8")as src:r=json.load(src)
    z=js(d/"metrics.json")
    assert r["sha256"]==meta[role+"_sha256"]==z["sha256"]==sha(f/"weights"/(role+".pt"))
    assert r["name"]==z["name"]==n and r["dataset"]==ds and r["seed"]==spec["seed"]
    assert identity(orig)==identity(r) and r["iou_thresholds"]==orig["iou_thresholds"]
    assert {k:v for k,v in r["arguments"].items()if k!="model"}=={k:v for k,v in orig["arguments"].items()if k!="model"}
    assert r["arguments"]["split"]=="val" and r["arguments"]["quantize"]==32
    assert z["max_native_ap_error"]<1e-7
    if full:assert z==json.loads(json.dumps(summarize(r),allow_nan=False))
    groups=z["groups"]
    curves=[];missing={}
    for k in KEYS:
        values,miss=paired_curves(r,k,counts)
        a=100*values[k]
        assert abs(a[0]-100*groups[k]["macro_ap"if k=="all"else"weighted_ap"])<1.e-8
        curves.append(a);missing[k]=miss
    rec=dict(name=n,dataset=ds,role=role,seed=r["seed"],weight=r["sha256"],metrics=sha(d/"metrics.json"),
             predictions=sha(pred),frames=len(r["frames"]),native_ap_error=z["max_native_ap_error"],
             absent=missing,shapes=z["input_shapes"],sources=len(set(x["source"] for x in r["frames"])),
             slender=curves[0][0],all=curves[1][0],pred_count=sum(len(x["scores"])for x in r["frames"]))
    return np.stack(curves,-1),rec

def seed_draws(m,stream):
    return np.random.default_rng(np.random.SeedSequence([DRAW,stream])).integers(0,m,(N_BOOT,m))

def range95(x):
    finite=np.isfinite(x)
    assert finite.sum()>.99*N_BOOT
    return np.quantile(x[finite],[.025,.975],method="linear").tolist()

def rep(a,stream):
    """(seed, original+bootstrap, endpoint) -> independent seed, source, joint replicates."""
    assert a.shape[1:]==(N_BOOT+1,2) and len(a)>=3
    i=seed_draws(len(a),stream)
    by_source=a[:,1:,:].mean(0)
    by_seed=a[i,0,:].mean(1)
    both=a[i,np.arange(1,N_BOOT+1)[:,None],:].mean(1)
    for k in (0,5,251,1402,N_BOOT-1):
        mult=np.bincount(i[k],minlength=len(a))
        np.testing.assert_allclose(both[k],mult@a[:,k+1,:]/len(a),atol=1e-10,rtol=0,equal_nan=True)
    return np.stack([by_source,by_seed,both])

def compare(candidate,base=None):
    """Source IDs are synchronized across groups. Baseline and candidate seeds never paired."""
    x=rep(candidate,1 if base is not None else 0)
    orig=candidate[:,0,:]
    ref=np.zeros(2) if base is None else base[:,0,:].mean(0)
    if base is not None:x=x-rep(base,0)
    result={}
    for j,key in enumerate(KEYS):
        vals=orig[:,j]
        center=vals.mean()
        loo=[float(np.delete(vals,i).mean()-ref[j])for i in range(len(vals))]
        d=dict(scores=vals.tolist(),mean=center,sd=stdev(vals.tolist()),value=center-ref[j],
               drop_one=loo,source95=range95(x[0,:,j]),seed95=range95(x[1,:,j]),joint95=range95(x[2,:,j]),
               valid_draws=int(np.isfinite(x[2,:,j]).sum()))
        if base is not None:
            d["baseline_mean"]=float(ref[j])
            d["baseline_sd"]=stdev(base[:,0,j].tolist())
            d["baseline_drop_one"]=[float(center-np.delete(base[:,0,j],i).mean()) for i in range(len(base))]
        result[key]=d
    return result
