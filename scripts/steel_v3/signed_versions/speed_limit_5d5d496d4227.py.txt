"""Fixed-candidate speed/accuracy study for the sealed U1 readout.
Only local NEU val and GC10 valid are allowed. No training or test-set access.
"""
from scripts.steel_v2 import common as C,statistics as ST
from scripts.steel_v3 import reporting as R,device_check as D
from models.steel_v3 import engine as E
from models.steel_unified import runtime as U
from models.steel_v2 import runtime as V
from pathlib import Path
import numpy as np,torch,sys,hashlib,time,gzip,json

OUT=C.ROOT/"reports/steel_v3/speed_limit9"
RUN=C.R/"steel_v3/speed_limit9"
LIMITS=(8,12,16,20,24)
TOL=dict(slender=.20,all=.50,residual=.20)
def lock(ds):
    assert ds in C.NAMES
    d=OUT/ds
    if d.exists():raise FileExistsError(d)
    files=[Path(__file__),Path(U.__file__),Path(U.N.__file__),Path(U.U.__file__),Path(V.__file__),
           Path(R.__file__),Path(ST.__file__),C.ROOT/"scripts/contour/metrics.py",
           C.ROOT/"scripts/metrics.py",C.ROOT/"scripts/steel_unified/study.py",
           C.ROOT/"reports/steel_unified/study_lock.json",
           C.ROOT/"reports/steel_unified"/ds/"best.json"]
    for s in C.SEEDS:
        folder=C.R/"steel_unified/bundles"/f"{ds}_s{s}"
        files.extend([folder/"manifest.json",folder/"detector.npz",folder/"trees.npz",folder/"axis.npz"])
    C.lock(d/"lock.json",files,dataset=ds,limits=LIMITS,primary="best",policy="smallest limit with validation slender drop <=0.20, all drop <=0.50, residual drop <=0.20",development_only=True)

def lockcheck(ds):
    p=OUT/ds/"lock.json"; z=C.load(p);assert z["dataset"]==ds and tuple(z["limits"])==LIMITS
    C.check(z["files"]);return z

@torch.inference_mode()
def detect(m,im,limit):
    x=m.tensor(im)
    raw=m.forward(x)
    m.host.copy_(raw[0],non_blocking=True);torch.cuda.current_stream(m.device).synchronize()
    rows=m.kernel.nms(m.host.numpy())
    if len(rows)>limit:
        rows=rows.copy();rows[limit:,4]=0.
    if len(rows):
        if m.variant=="unified":
            m.post.replay()
            m.tiny.copy_(m.small[0],non_blocking=True);torch.cuda.current_stream(m.device).synchronize()
        z=m.kernel.features(rows,m.window,m.tiny.numpy())
        rows=m.kernel.apply(rows,m.window,z,4,.5)
    return rows[rows[:,4]>.001].copy()

def run(ds):
    lockcheck(ds)
    for s in C.SEEDS:
        ref=R.S.check_reference(ds,s,"best")
        imgs=[R.A.get(ds,f["name"]) for f in ref["frames"]]
        m=E.Engine(E.BUNDLES/"base"/f"{ds}_s{s}","unified","cuda:0","fp16","original",True,True,True)
        for limit in LIMITS:
            rows=[]
            for im in imgs: rows.append(detect(m,im,limit))
            code=hashlib.sha256(f"speed_limit:{ds}:{s}:{limit}:{C.sha(OUT/ds/'lock.json')}".encode()).hexdigest()
            r=R.save(RUN/ds/f"s{s}"/f"limit{limit}.json.gz",OUT/ds/"lock.json",ref,rows,f"u1_limit_{ds}_{s}_{limit}",code)
            C.save(OUT/ds/f"s{s}"/f"limit{limit}.json",dict(dataset=ds,seed=s,limit=limit,source=C.sha(OUT/ds/"lock.json"),sha=C.sha(RUN/ds/f"s{s}"/f"limit{limit}.json.gz")))
            print(ds,s,limit,"done",flush=True)
        del m;torch.cuda.empty_cache()
    summarize(ds)

def summarize(ds):
    lockcheck(ds)
    base= C.load(OUT/ds/"best.json") if (OUT/ds/"best.json").is_file() else None
    values={};files=[OUT/ds/"lock.json"]
    for limit in LIMITS:
        ms=[]
        for s in C.SEEDS:
            p=RUN/ds/f"s{s}"/f"limit{limit}.json.gz";r=C.readgz(p);files.append(p);files.append(OUT/ds/f"s{s}"/f"limit{limit}.json")
            assert r["seed"]==s
            cur,measure=ST.calculate(r,ST.design(C.readgz(R.ref(ds,"best","r0",42)))[1])
            ms.append(dict(slender=100*measure["groups"]["slender"]["weighted_ap"],all=100*measure["groups"]["all"]["macro_ap"],residual=100*measure["groups"]["slender"]["without_dominant"]))
        values[str(limit)]=dict(individual=ms,mean={k:float(np.mean([q[k] for q in ms])) for k in ms[0]})
    ref={}
    for s in C.SEEDS:
        r=C.readgz(R.ref(ds,"best","unified",s));_,m=ST.calculate(r,ST.design(C.readgz(R.ref(ds,"best","r0",42)))[1])
        for k,v in (("slender",m["groups"]["slender"]["weighted_ap"]),("all",m["groups"]["all"]["macro_ap"]),("residual",m["groups"]["slender"]["without_dominant"])):
            ref.setdefault(k,[]).append(100*v)
    ref={k:float(np.mean(v)) for k,v in ref.items()}
    eligible=[]
    for limit,v in values.items():
        delta={k:v["mean"][k]-ref[k] for k in ref}
        values[limit]["delta_vs_limit24"]=delta
        if all(delta[k]>=-TOL[k] for k in delta):eligible.append(int(limit))
    chosen=min(eligible) if eligible else 24
    C.save(OUT/ds/"result.json",dict(dataset=ds,development_only=True,limits=LIMITS,reference=ref,values=values,eligible=eligible,chosen=chosen,policy=TOL,files=C.hashes(files)))
    print(ds,"chosen",chosen,"eligible",eligible,flush=True)

if __name__=="__main__":
    C.guard();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    if sys.argv[1]=="lock":lock(sys.argv[2])
    elif sys.argv[1]=="run":run(sys.argv[2])
    elif sys.argv[1]=="verify":summarize(sys.argv[2])
    else:raise ValueError(sys.argv[1])
