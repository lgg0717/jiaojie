"""Check every deployable backend independently and repeat the latency comparison in paired order."""
from scripts.steel_v2 import common as C,deploy_eval as A,latency as L,test_spatial as U
from scripts.steel_v2.deploy_eval import S,P,I,V,V1,OLD,ST
from models.steel_v2 import spatial as W
from pathlib import Path
import torch, cv2, gc, sys, numpy as np

MODES=("nhwc","mixed")
DOC=C.OUT/"空间卷积复核预设.md"
TAGS=("v1_fast","v1_fast_input")+tuple(k+"_"+mode for k in ("joint","r0") for mode in V.MODES)+tuple("spatial_"+m for m in MODES)

def paths(ds,ver):
    S.paths(ds,ver)
    return U.OUT/ver/ds,C.RUN/"spatial"/ver/ds

def inputs(ds,ver):
    p=U.OUT/"train_check.json"
    assert C.load(p)["files"]==U.files()
    return {**L.signature(ds,ver),**U.files(),**C.hashes([p,Path(__file__),DOC,L.directory(ds,ver)/"lock.json"])}

def lock(ds,ver):
    d,z=paths(ds,ver)
    assert not d.exists() and not z.exists()
    C.lock(d/"lock.json",[C.ROOT/q for q in inputs(ds,ver)],modes=MODES,weights="best",
           frames=L.NTEST,warmup=L.WARMUP,minimum_reduction=.03,upper_p95=1.05,precision_margin=.20)

def checked(ds,ver):
    d,_=paths(ds,ver)
    assert C.load(d/"lock.json")["files"]==inputs(ds,ver)
    return L.checked(ds,ver)

def receipt(ds,ver,m,s):
    d,z=paths(ds,ver)
    return d/m/f"s{s}.json",z/m/f"s{s}.json.gz"

def launch(ds,ver,verify):
    d,_=paths(ds,ver)
    for m in MODES:
        for s in C.SEEDS:
            p,path=receipt(ds,ver,m,s)
            if verify:assert path.exists() and p.exists()
            engine=W.Detector(P.folder(ds,s,ver),L.GPU,m,True,True)
            upstream=S.file(ds,ver,"best","joint",s)
            a=C.readgz(upstream)
            A.compare_frames(ds,ver,"spatial_"+m,s,"joint",engine,a,d,upstream,p,path)
            del engine
            gc.collect();torch.cuda.empty_cache()

def summary(ds,ver):
    d,z=paths(ds,ver)
    v,res=S.paths(ds,ver)
    a,base=A.folders(ds,ver)
    official=C.load(v/"result.json")
    backends=C.load(a/"summary.json")
    assert backends["batch"]==1
    reference=C.readgz(S.baseline(ds,"r0",42,"best"))
    names,counts=ST.design(reference)
    signed=[a/"summary.json",d/"lock.json",base/"curves.npz",res/"best/curves.npz",v/"result.json"]
    def load(f,arm):
        with np.load(f,allow_pickle=False) as arr:return {k:arr[arm+"_"+k] for k in ST.KEYS}
    full=load(res/"best/curves.npz","joint")
    outputs={};allrows={}
    for m in MODES:
        src=[];info=[];same=True
        for s in C.SEEDS:
            p,f=receipt(ds,ver,m,s)
            r=C.load(p)
            C.check(r["files"])
            same=bool(same and r["same_backend_nms_exact"])
            signed.extend([p,f])
            det=C.readgz(f)
            assert ST.EF.identity(det)==ST.EF.identity(reference) and det["seed"]==s
            v1,v2=ST.calculate(det,counts)
            src.append(v1);info.append(v2)
        candidates=ST.stack(src)
        alt={"r0":load(base/"curves.npz","r0_"+m),"v1":load(base/"curves.npz","v1"),
             "reference":full,"unmodified":load(base/"curves.npz","joint_"+m),
             "original_r0":load(res/"best/curves.npz","r0"),"original_v1":load(res/"best/curves.npz","v1")}
        if ver=="rare":alt["flat"]=load(res/"best/curves.npz","flat")
        cmp={"joint_minus_"+key:ST.compare(candidates,values,names) for key,values in alt.items()}
        test=ST.decide(ds,ver,cmp,official["budgets"]["hit"])
        c2={**cmp,"joint_minus_r0":cmp["joint_minus_original_r0"],"joint_minus_v1":cmp["joint_minus_original_v1"]}
        test2=ST.decide(ds,ver,c2,official["budgets"]["hit"])
        tests=dict(batch=official["decision"]["accepted"],batch1=test["accepted"],same=same,
              versus_original=test2["accepted"],within_margin=all(cmp["joint_minus_reference"][k]["value"]>=-.2 for k in A.METRICS))
        outputs[m]=dict(decision=test,original_references=test2,tests=tests,eligible=all(tests.values()),comparisons=cmp,
                   individual=info,mean=ST.means(info),seeds=C.SEEDS,scores={k:v[:,0].tolist() for k,v in candidates.items()})
        allrows.update({m+"_"+k:v for k,v in candidates.items()})
        print(ds,m,tests,[round(candidates[q][:,0].mean(),4) for q in A.METRICS],flush=True)
    p=z/"curves.npz"
    C.save_np(p,**allrows)
    C.save(d/"summary.json",dict(inputs=C.hashes([p,*signed]),modes=outputs,batch=1,dataset=ds,version=ver))

def draws(ds):
    rng=np.random.default_rng(L.RANDOM+2)
    items=[x+"."+y for x in L.TASKS for y in TAGS]
    return [(n,rng.permutation(items).tolist()) for n in I.samples(ds,L.WARMUP+L.NTEST,L.RANDOM)]

@torch.inference_mode()
def functions(ds,ver,s):
    old=OLD.FastDetector(A.prior(ds,s),L.GPU,graph_batch=1)
    model={}
    for mode in V.MODES:
        model["r0_"+mode]=A.base_runner(ds,s,mode)
        model["joint_"+mode]=V.Detector(P.folder(ds,s,ver),L.GPU,mode=mode,graph=True,use_native=True)
    for mode in MODES:
        model["spatial_"+mode]=W.Detector(P.folder(ds,s,ver),L.GPU,mode=mode,graph=True,use_native=True)
    fast=lambda im:V.original(old.forward(model["joint_fp32"].tensor(im))[0],ds,.25)
    impl={"v1_fast":(lambda x:old.forward(x)[0],lambda im:old.predict([im],.25)[0]),
          "v1_fast_input":(lambda x:old.forward(x)[0],fast)}
    impl.update({tag:(k.forward,k.predict) for tag,k in model.items()})
    assert set(impl)==set(TAGS)
    return {task+"."+name:methods[j] for name,methods in impl.items() for j,task in enumerate(L.TASKS)}

def stats(rows):
    assert len(rows)==L.NTEST
    return {q:{k:L.distribution([v["ms"][q+"."+k] for v in rows]) for k in TAGS} for q in L.TASKS}

def timed(ds,ver,verify):
    d,_=paths(ds,ver)
    original=L.directory(ds,ver)/"cuda.json"
    first=C.load(original)
    C.check(first["files"])
    check=C.load(d/"summary.json")
    C.check(check["inputs"])
    sources=C.hashes([d/"summary.json",original,d/"lock.json"])
    paths_used=[];seeds=[]
    for s in C.SEEDS:
        path=d/f"latency_s{s}.json"
        paths_used.append(path)
        if not path.exists():
            assert not verify
            torch.cuda.reset_peak_memory_stats()
            y=L.sample(ds,L.GPU,functions(ds,ver,s),draws(ds),TAGS,())
            C.save(path,dict(inputs=sources,dataset=ds,version=ver,seed=s,**y,summary=stats(y["measurements"])))
            gc.collect();torch.cuda.empty_cache()
        r=C.load(path)
        assert r["inputs"]==sources and r["seed"]==s and r["summary"]==stats(r["measurements"])
        assert r["cv_threads"]==1 and r["cpu_threads"]==2 and r["batch"]==1
        for (n,order),rec in zip(draws(ds)[L.WARMUP:],r["measurements"],strict=True):
            assert rec["order"]==order and rec["name"]==n and set(order)==set(rec["ms"])==set(rec["counts"])
            assert all(t>0 and np.isfinite(t) for t in rec["ms"].values())
        seeds.append(r)
        print(ds,s,{k:round(w["median"],3) for k,w in r["summary"]["bgr"].items()},flush=True)
    agg={q:{k:{stat:np.median([t["summary"][q][k][stat] for t in seeds]) for stat in seeds[0]["summary"][q][k]}
        for k in TAGS} for q in L.TASKS}
    basic=first["recommendation"]
    previous=("joint_"+basic) if basic else None
    baseline=agg["bgr"][previous] if previous else None
    eligible=[];choices={}
    for m in MODES:
        tag="spatial_"+m
        latency=agg["bgr"][tag]
        tests=dict(accuracy=check["modes"][m]["eligible"],
               p50=baseline is None or latency["median"]<=.97*baseline["median"],
               p95=baseline is None or latency["p95"]<=1.05*baseline["p95"])
        choices[tag]=tests
        if all(tests.values()):eligible.append(tag)
    selected=min(eligible,key=lambda k:agg["bgr"][k]["median"]) if eligible else previous
    paired={}
    if selected is not None:
        for tag in TAGS:
            paired[tag]={q:[L.distribution([row["ms"][q+"."+selected]-row["ms"][q+"."+tag] for row in a["measurements"]])
                             for a in seeds] for q in L.TASKS}
    C.save(d/"latency.json",dict(inputs=sources,files=C.hashes(paths_used),version=ver,dataset=ds,summary=agg,
           eligible=eligible,tests=choices,previous=previous,chosen=selected,paired_deltas=paired))
    print(ds,"chosen",selected,choices,flush=True)

if __name__=="__main__":
    C.guard();torch.set_num_threads(2);cv2.setNumThreads(1)
    action,ver=sys.argv[1:3]
    assert action in ("lock","run","verify","timing","summarize","predict")
    for ds in sys.argv[3:] or S.T.DS:
        if action=="lock":lock(ds,ver);continue
        if not checked(ds,ver):continue
        if action in ("predict","run","verify"):launch(ds,ver,action=="verify")
        if action in ("summarize","run","verify"):summary(ds,ver)
        if action in ("timing","run","verify"):timed(ds,ver,action=="verify")
