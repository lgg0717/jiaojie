"""Re-evaluate a local portable Engine (batch one) on authorized development sets only."""
from scripts.steel_v3 import device_check as D,device_pack as P,reporting as R
from scripts.steel_v3.reporting import A,S,ST,C
from models.steel_v3 import engine as E
from pathlib import Path
import gc,sys
import numpy as np,torch
from scripts.steel_unified.release import CODE

DOC=P.OUT/"预设.md"
PREC=("fp32","fp16")
CANVAS=("square","original")
def paths(ds,version):
    assert ds in C.NAMES and version in ("base","paired")
    return P.OUT/version/ds,C.R/"steel_v3/accuracy"/version/ds

def name(ds,version,s):
    return E.BUNDLES/version/f"{ds}_s{s}"

def original(ds,s,arm):
    if arm in R.BASE:return R.ref(ds,"best",arm,s)
    assert arm=="paired"
    return R.target(C.R/"steel_v3/parity",ds,"best",s,"full")

def lock(ds,version):
    d,store=paths(ds,version)
    assert not store.exists()
    files=[DOC,Path(__file__),Path(D.__file__),Path(E.__file__),Path(P.__file__),Path(C.__file__),
           P.OUT/f"{ds}_input.json",P.INPUT/f"{ds}.zip",Path(R.__file__),Path(ST.__file__),
           *[C.ROOT/q for q in CODE if q.startswith("models/")],C.ROOT/"models/steel_v3/parity.py",
           C.ROOT/"models/steel_v3/sections.py",C.ROOT/"scripts/metrics.py",C.ROOT/"scripts/contour/metrics.py",
           C.ROOT/"scripts/steel_v2/study.py",C.ROOT/"scripts/steel_v2/deploy_eval.py",
           C.ROOT/"scripts/steel_v2/test_runtime.py",C.ROOT/"reports/steel_unified/study_lock.json"]
    C.check(C.load(P.OUT/f"{ds}_input.json")["files"])
    if version=="paired":
        decision=C.ROOT/"reports/steel_v3/parity"/ds/"formal.json"
        assert C.load(decision)["decision"]["accepted"]
        C.check(C.load(decision)["files"]);files.append(decision)
    if ds=="gc10" and version=="paired":
        g=C.ROOT/"reports/steel_v3/parity/neu/formal.json"
        assert C.load(g)["advance_gc10"];files.append(g)
    for s in C.SEEDS:
        folder=name(ds,version,s)
        m=E.archive(folder)
        assert m["input_checksum"]==C.sha(P.INPUT/f"{ds}.zip") and m["seed"]==s
        assert m["variants"]==[*R.BASE]+(["paired"] if version=="paired" else [])
        files.extend([folder/"manifest.json",*[folder/q for q in m["weights"]]])
        for kind in m["variants"]:
            p=original(ds,s,kind);files.append(p)
            a=C.readgz(p)
            assert a["dataset"]==ds and a["seed"]==s
            if kind in ("student","r0"):assert m["source"][kind]==a["sha256"]
    C.lock(d/"lock.json",files,ds=ds,version=version,canvas=CANVAS,precision=PREC,backend="spatial",
           warm=24,measured=144,variants=m["variants"],batch=1,seeds=C.SEEDS)

def check(ds,version):
    d,_=paths(ds,version)
    doc=C.load(d/"lock.json")
    assert doc["ds"]==ds and doc["version"]==version
    C.check(doc["files"])
    return doc

def path(ds,version,canvas,arm,s,prec):
    d,q=paths(ds,version)
    f=canvas+"/"+arm+"_"+prec+"/s"+str(s)
    return d/(f+".json"),q/(f+".json.gz")

@torch.inference_mode()
def generate(ds,version,canvas,arm,s,prec):
    folder=name(ds,version,s)
    ref=S.check_reference(ds,s,"best")
    expected=C.readgz(original(ds,s,arm))
    assert ST.EF.identity(ref)==ST.EF.identity(expected)
    m=E.Engine(folder,arm,"cuda:0",prec,canvas,True,True,prec=="fp16")
    assert m.graph is not None and m.pre is not None
    delta=np.asarray(C.WINDOW[ds])-m.window
    assert np.array_equal(delta[:2],delta[2:])
    rows=[];native_differences=[];changes=[]
    for i,(frame,exp) in enumerate(zip(ref["frames"],S.as_rows(expected),strict=True)):
        im=A.get(ds,frame["name"])
        x=m.tensor(im)
        if i<3:
            l,t,r,b=m.window
            a,c,e,f=C.WINDOW[ds]
            torch.testing.assert_close(x[:,:,t:b,l:r],A.V.tensor([im],ds,"cuda:0")[:,:,c:f,a:e],rtol=0,atol=0)
        y=m.forward(x)
        result=m.postprocess(y,x).copy()
        if i<8:
            assert y.isfinite().all()
            ref_nms=A.V.reference(y.clone())[0]
            fast_nms=m.kernel.nms(y[0].cpu().numpy())
            native_differences.append(dict(frame=i,exact=bool(np.array_equal(ref_nms,fast_nms)),
                detail=D.compare(ref_nms,fast_nms) if not np.array_equal(ref_nms,fast_nms) else None))
            np.testing.assert_array_equal(m.original(result,.25),m.predict(im,.25))
        result[:,:4]+=delta.astype(np.float32)
        rows.append(result)
        changes.append(D.compare(A.V.original(exp,ds,.25),A.V.original(result,ds,.25)))
    audit,data=path(ds,version,canvas,arm,s,prec)
    d,_=paths(ds,version)
    sha=E.digest(folder/"manifest.json")
    z=R.save(data,d/"lock.json",ref,rows,f"{version}_{ds}_{arm}_{prec}_{canvas}_{s}",sha)
    C.save(audit,dict(canvas=canvas,precision=prec,method=arm,seed=s,dataset=ds,version=version,n=len(rows),
           batch=1,source=sha,cxx_probes=native_differences,original_batch8_discrepancies=D.errors(changes),
           sha=C.sha(data),lock=C.sha(d/"lock.json")))
    print(ds,version,canvas,arm,s,prec,float(np.mean(z["native_ap"])),flush=True)

def metrics(r):
    result={}
    for k in ("all","slender","other"):
        v=ST.M.group_metrics(r,k)[0]
        result[k]=100*v["macro_ap" if k=="all" else "weighted_ap"]
        if k=="slender":result["residual"]=100*v["without_dominant"]
    result["native"]=100*float(np.mean(r["native_ap"]))
    result["recall"]=ST.rates(r,"all")["all_50"]["recall"]
    return result

def summary(ds,version,generate_outputs):
    doc=check(ds,version)
    d,_=paths(ds,version)
    result={};files=[d/"lock.json"]
    if generate_outputs:E.UN.compile_ext()
    for arm in doc["variants"]:
        def average(rows):
            return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
        ref=[metrics(C.readgz(original(ds,s,arm))) for s in C.SEEDS]
        original_mean=average(ref)
        result[arm]=dict(reference=original_mean,reference_individual=ref)
        for canvas in CANVAS:
            for prec in PREC:
                values=[];noise=[]
                for s in C.SEEDS:
                    audit,data=path(ds,version,canvas,arm,s,prec)
                    if generate_outputs and not audit.is_file():
                        generate(ds,version,canvas,arm,s,prec)
                        gc.collect();torch.cuda.empty_cache()
                    info=C.load(audit)
                    assert info["lock"]==C.sha(d/"lock.json") and info["sha"]==C.sha(data)
                    assert info["source"]==C.sha(name(ds,version,s)/"manifest.json")
                    files.extend([audit,data])
                    r=C.readgz(data)
                    assert r["seed"]==s and r["dataset"]==ds and r["student_sha256"]==info["source"]
                    assert ST.EF.identity(r)==ST.EF.identity(C.readgz(original(ds,s,arm)))
                    values.append(metrics(r));noise.append(info["original_batch8_discrepancies"])
                avg=average(values)
                result[arm][canvas+"_"+prec]=dict(mean=avg,individual=values,discrepancies=noise,
                       delta_from_reference={k:avg[k]-v for k,v in original_mean.items()})
    C.save(d/"accuracy.json",dict(dataset=ds,version=version,development_only=True,seeds=C.SEEDS,
           reference_batch=8,batch=1,files=C.hashes(files),result=result))
    print(ds,version,"validated",C.sha(d/"accuracy.json"),flush=True)

if __name__=="__main__":
    C.guard();D.start()
    a,ds,version=sys.argv[1:]
    if a=="lock":lock(ds,version)
    elif a in ("run","verify"):summary(ds,version,a=="run")
    elif a=="check":check(ds,version)
    else:raise ValueError(a)
