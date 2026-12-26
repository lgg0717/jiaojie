"""Paired, serialized batch-one latency from device input or from decoded in-memory BGR."""
from scripts.steel_v2 import common as C, deploy_eval as A
from scripts.steel_v2.deploy_eval import S, P, I, V, V1, N, OLD, ST
from pathlib import Path
from time import perf_counter_ns
import sys, platform, gc
import torch, cv2, numpy as np

OUT=C.OUT/"latency"
DOC=A.DOC
RANDOM=20261228
WARMUP=24
NTEST=144
TASKS=("device","bgr")
GPU="cuda:0"
def tags(dev):
    fixed=["r0","v1","v1_fast","v1_fast_input","joint"]
    modes=V.MODES if dev==GPU else V.MODES[:1]
    return fixed+[a+"_"+m for m in modes for a in ("r0","joint")]

def directory(ds,version):
    S.paths(ds,version)
    return OUT/version/ds

def target(ds,version,dev,seed):
    return directory(ds,version)/dev.split(":")[0]/f"s{seed}.json"

def signature(ds,version):
    d,_=A.folders(ds,version)
    return {**A.sources(ds,version),**C.hashes([Path(__file__),d/"lock.json",C.FOLDS[ds]])}

def lock(ds,version):
    d=directory(ds,version)
    assert not d.exists()
    C.lock(d/"lock.json",[C.ROOT/k for k in signature(ds,version)],
         benchmark="single_serial",warmup=WARMUP,records=NTEST,random=RANDOM,seeds=C.SEEDS,
         devices=["cpu",GPU],cpu=tags("cpu"),gpu=tags(GPU),threads=2,cv_threads=1,
         inputs=TASKS,threshold=.25,summary="median of seed medians and median of seed p95")

def checked(ds,version):
    d=directory(ds,version)
    assert C.load(d/"lock.json")["files"]==signature(ds,version)
    if not A.checked(ds,version):return False
    audit=A.folders(ds,version)[0]/"summary.json"
    C.check(C.load(audit)["inputs"])
    return True

def inputs(ds,version):
    return C.hashes([directory(ds,version)/"lock.json",A.folders(ds,version)[0]/"summary.json",
            S.paths(ds,version)[0]/"result.json"])

def draws(ds,dev):
    names=I.samples(ds,WARMUP+NTEST,RANDOM)
    rng=np.random.default_rng(RANDOM+1)
    runs=[x+"."+y for x in TASKS for y in tags(dev)]
    assert len(names)==len(set(names))==WARMUP+NTEST
    return [(n,rng.permutation(runs).tolist()) for n in names]

def setup(ds,version,dev,s):
    cuda=dev==GPU
    standard=V1.Detector(A.prior(ds,s),dev)
    fast=OLD.FastDetector(A.prior(ds,s),dev,graph_batch=1 if cuda else None)
    bundle=P.folder(ds,s,version)
    proc={"r0":A.base_runner(ds,s,"fp32",dev,False,False),
          "joint":V.Detector(bundle,dev,mode="fp32",graph=False,use_native=False)}
    for mode in V.MODES if cuda else V.MODES[:1]:
        proc["r0_"+mode]=A.base_runner(ds,s,mode,dev,graph=cuda,native=True)
        proc["joint_"+mode]=V.Detector(bundle,dev,mode=mode,graph=cuda,use_native=True)
    def fast_input(image):
        x=proc["joint_fp32"].tensor(image)
        return V.original(fast.forward(x)[0],ds,.25)
    functions={"v1":(lambda x:standard.forward(x)[0],lambda im:standard.predict([im],.25)[0]),
               "v1_fast":(lambda x:fast.forward(x)[0],lambda im:fast.predict([im],.25)[0]),
               "v1_fast_input":(lambda x:fast.forward(x)[0],fast_input)}
    functions.update({name:(obj.forward,obj.predict) for name,obj in proc.items()})
    assert set(functions)==set(tags(dev))
    return {task+"."+name:methods[i] for name,methods in functions.items() for i,task in enumerate(TASKS)}

def distribution(data):
    a=np.asarray(data,np.float64)
    assert len(a)==NTEST and np.isfinite(a).all()
    return dict(median=np.median(a),p95=np.percentile(a,95),mean=a.mean(),p90=np.percentile(a,90),maximum=a.max())

def summarize(rows,dev):
    measurements={}
    paired={}
    methods=tags(dev)
    for task in TASKS:
        take=lambda k:np.asarray([row["ms"][task+"."+k] for row in rows])
        measurements[task]={k:distribution(take(k)) for k in methods}
        controls=[("joint","v1"),("joint","r0"),("v1_fast_input","v1_fast")]
        for k in methods:
            if k.startswith("joint_"):
                controls.extend((k,q) for q in ("r0","joint","v1","v1_fast","v1_fast_input","r0_"+k[6:]))
        paired[task]={a+"_minus_"+b:distribution(take(a)-take(b)) for a,b in controls}
    return dict(summary=measurements,paired=paired)

def audit(ds,version,dev,s):
    f=target(ds,version,dev,s)
    r=C.load(f)
    assert r["inputs"]==inputs(ds,version)
    assert r["device"]==dev and r["dataset"]==ds and r["version"]==version and r["seed"]==s
    rows=r["measurements"]
    assert len(rows)==NTEST and r["warmup"]==WARMUP
    assert r["cpu_threads"]==2 and r["cv_threads"]==1 and r["batch"]==1 and r["threshold"]==.25
    for (n,order),row in zip(draws(ds,dev)[WARMUP:],rows,strict=True):
        assert row["name"]==n and row["order"]==order and set(order)==set(row["ms"])==set(row["counts"])
        assert all(v>0 and np.isfinite(v) for v in row["ms"].values())
        for tag in tags(dev):
            assert row["counts"]["device."+tag]>=row["counts"]["bgr."+tag]>=0
    assert all(r[key]==val for key,val in summarize(rows,dev).items())
    print("timing",ds,version,s,dev,{k:round(m["median"],3) for k,m in r["summary"]["bgr"].items()},flush=True)
    return r

@torch.inference_mode()
def measure(ds,version,dev,s):
    f=target(ds,version,dev,s)
    if f.exists():return audit(ds,version,dev,s)
    ready=inputs(ds,version)
    if dev==GPU:torch.cuda.reset_peak_memory_stats()
    programs=setup(ds,version,dev,s)
    result=sample(ds,dev,programs,draws(ds,dev),tags(dev),("r0_fp32","joint_fp32"))
    C.save(f,dict(inputs=ready,seed=s,version=version,dataset=ds,device=dev,
         **result,**summarize(result["measurements"],dev)))
    return audit(ds,version,dev,s)

@torch.inference_mode()
def sample(ds,dev,programs,traffic,methods,match):
    rows=[]
    sync=torch.cuda.synchronize if dev==GPU else lambda:None
    start=C.stamp()
    differs={tag:0 for tag in match}
    for j,(n,order) in enumerate(traffic):
        im=I.image(ds,n)
        x=V.tensor([im],ds,dev)
        ms={};outputs={}
        assert set(order)==set(programs)
        for key in order:
            arg=im if key.startswith("bgr.") else x
            invoke=programs[key]
            sync()
            before=perf_counter_ns()
            a=invoke(arg)
            sync()
            after=perf_counter_ns()
            ms[key]=(after-before)*1e-6
            assert a.dtype==np.float32 and a.ndim==2 and a.shape[1]==6 and np.isfinite(a).all()
            outputs[key]=a.copy()
        for method in methods:
            p=outputs["device."+method]
            q=outputs["bgr."+method]
            np.testing.assert_array_equal(q,V.original(p,ds,.25))
            if "v1" in methods and method in ("v1_fast","v1_fast_input"):np.testing.assert_array_equal(p,outputs["device.v1"])
            if method in differs:
                differs[method]+=int(not np.array_equal(p,outputs["device."+method.split("_")[0]]))
        if j>=WARMUP:rows.append(dict(name=n,order=order,ms=ms,counts={k:len(a) for k,a in outputs.items()}))
    return dict(started=start,finished=C.stamp(),
         name=torch.cuda.get_device_name() if dev==GPU else platform.processor(),
         cpu_threads=torch.get_num_threads(),cv_threads=cv2.getNumThreads(),warmup=WARMUP,batch=1,threshold=.25,
         torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,opencv=cv2.__version__,
         peak_all_loaded_mib=torch.cuda.max_memory_allocated()/2**20 if dev==GPU else None,
         fp32_reference_differences=differs,measurements=rows)

def report(ds,version,dev,records):
    f=directory(ds,version)/(dev.split(":")[0]+".json")
    def aggregate(task,k,loss):
        return {name:float(np.median([r[loss][task][k][name] for r in records])) for name in records[0][loss][task][k]}
    summary={q:{task:{k:aggregate(task,k,q) for k in records[0][q][task]} for task in TASKS} for q in ("summary","paired")}
    recommendation=None;eligible=[]
    if dev==GPU:
        p=A.folders(ds,version)[0]/"summary.json"
        tests=C.load(p)["eligibility"]
        eligible=[m for m in V.MODES if tests[m]["eligible"] and all(v["fp32_reference_differences"]["joint_fp32"]==0
                                              for v in records if m=="fp32")]
        if eligible:
            recommendation=min(eligible,key=lambda m:summary["summary"]["bgr"]["joint_"+m]["median"])
    C.save(f,dict(inputs=inputs(ds,version),seeds=C.SEEDS,files=C.hashes([target(ds,version,dev,s) for s in C.SEEDS]),
        recommendation=recommendation,eligible=eligible,dataset=ds,device=dev,version=version,**summary))
    print(ds,version,dev,"recommendation",recommendation,flush=True)

if __name__=="__main__":
    C.guard()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    action,version=sys.argv[1:3]
    assert action in ("lock","cpu","cuda","verify")
    for ds in sys.argv[3:] or S.T.DS:
        if action=="lock":lock(ds,version);continue
        if not checked(ds,version):continue
        devices=[GPU,"cpu"] if action=="verify" else [GPU if action=="cuda" else "cpu"]
        for dev in devices:
            data=[]
            for seed in C.SEEDS:
                data.append((audit if action=="verify" else measure)(ds,version,dev,seed))
                gc.collect()
                if dev==GPU:torch.cuda.empty_cache()
            report(ds,version,dev,data)
