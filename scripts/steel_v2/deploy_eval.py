"""Run actual numerical bundles on the development splits. Every row is regenerated from BGR."""
from scripts.steel_v2 import common as C, study as S, test_runtime as I
from scripts.steel_v2 import package as P, statistics as ST
from models.steel_v2 import runtime as V, native as N, edges as E
from models import contour_runtime as V1
from models.contour_fast import runtime as OLD, native as OLDN
from ultralytics.nn.tasks import load_checkpoint
from scripts.contour.source import dump_records
from pathlib import Path
import numpy as np, torch, cv2, sys, gc
import hashlib
OUT=C.OUT/"deploy"
STORE=C.RUN/"deploy"
DOC=C.OUT/"部署复核预设.md"
METRICS=("slender","all","slender_without_dominant")
ARMS=("v1",)+tuple(a+"_"+m for a in ("r0","joint") for m in V.MODES)

def seeds(ds,arm):
    return ST.joint.FIVE if ds=="neu" and arm.startswith("r0") else C.SEEDS

def folders(ds,version):
    S.paths(ds,version)
    return OUT/version/ds,STORE/version/ds

def prior(ds,s):
    return C.R/f"contour_packages/{ds}_s{s}_best"

def base(ds,s):
    return C.R/f"{ds}_r0_s{s}/weights/best.pt"

def sources(ds,version):
    d,_=S.paths(ds,version)
    deps=[Path(__file__),Path(I.__file__),Path(S.__file__),Path(ST.__file__),S.PLAN,DOC,d/"lock.json",
        Path(N.__file__),N.SOURCE,N.dest()/N.LIB,N.dest()/"build.json",Path(OLD.__file__),Path(OLDN.__file__),
        OLDN.CPP,OLDN.files(),OLDN.dest()/"build.json",Path(V1.__file__),Path(V.__file__),Path(E.__file__),
        C.ROOT/"scripts/contour_delivery/benchmark.py",C.ROOT/"scripts/contour/source.py",
        C.ROOT/"models/peer/network.py",C.ROOT/"models/regression.py",C.ROOT/"models/contour/forest.py"]
    for s in seeds(ds,"r0"):
        f=base(ds,s)
        assert C.sha(f)==C.load(f.parent.parent/"record.json")["best_sha256"]==C.readgz(S.baseline(ds,"r0",s,"best"))["sha256"]
        deps.append(f)
        if s in C.SEEDS:
            b=prior(ds,s)
            deps.extend(b/q for q in ("manifest.json",*V1.FILES))
            deps.extend(P.folder(ds,s,version,role)/"manifest.json" for role in S.ROLES)
            V1.check(b)
    return C.hashes(deps)

def lock(ds,version):
    d,store=folders(ds,version)
    assert not store.exists() and not d.exists()
    C.lock(d/"lock.json",[C.ROOT/p for p in sources(ds,version)],batch=1,reference_batch=8,
        modes=V.MODES,arms=ARMS,primary="best",limits=METRICS,drop_tolerance=.2,choose="eligible_minimum_bgr_median")

def checked(ds,version):
    d,_=folders(ds,version)
    info=C.load(d/"lock.json")
    assert info["files"]==sources(ds,version) and info["arms"]==list(ARMS)
    dr,_=S.paths(ds,version)
    if (dr/"gate.json").exists():
        assert not S.admitted(ds,version) and not C.load(dr/"gate.json")["validation_used"]
        return False
    assert S.admitted(ds,version)
    result=C.load(dr/"result.json")
    C.check(result["files"])
    for role in S.ROLES:C.check(C.load(dr/(role+".json"))["files"])
    return True

def paths(ds,version,arm,s):
    d,p=folders(ds,version)
    assert arm in ARMS and s in seeds(ds,arm)
    return d/arm/f"s{s}.json",p/arm/f"s{s}.json.gz"

def get(ds,n):
    return I.image(ds,n,"val" if ds=="neu" else "valid")

def exact(a,b):
    assert len(a)==len(b)
    for t,q in zip(a,b,strict=True):np.testing.assert_array_equal(t,q)

def base_runner(ds,s,mode,device="cuda:0",graph=True,native=True):
    net=load_checkpoint(base(ds,s),device=torch.device(device),fuse=True)[0].float().eval().requires_grad_(False)
    assert net.model[-1].nc==len(C.NAMES[ds]) and net.yaml["steel_architecture"]=="r0"
    return V.Runner(net,ds,None,mode,graph,native)

def runner(ds,s,version,arm):
    if arm=="v1":return OLD.FastDetector(prior(ds,s),"cuda:0",graph_batch=1)
    kind,mode=arm.split("_")
    if kind=="r0":return base_runner(ds,s,mode)
    assert kind=="joint"
    return V.Detector(P.folder(ds,s,version),"cuda:0",mode=mode,graph=True,use_native=True)

@torch.inference_mode()
def batch(ds,version,role,s):
    d,_=folders(ds,version)
    target=d/"batch8"/f"{role}_s{s}.json"
    bundle=P.folder(ds,s,version,role)
    net=V.Detector(bundle,"cuda:0",graph=False,use_native=True)
    orig=S.file(ds,version,role,"student",s)
    corr=S.file(ds,version,role,"joint",s)
    raw,adj=map(C.readgz,(orig,corr))
    assert ST.EF.identity(raw)==ST.EF.identity(adj) and raw["sha256"]==net.meta["source"]
    ref=S.as_rows(raw)
    expected=S.as_rows(adj)
    total=0; fast=0
    for j in range(0,len(ref),8):
        images=[get(ds,f["name"]) for f in raw["frames"][j:j+8]]
        x=V.tensor(images,ds,"cuda:0")
        decoded=net.compute(x)
        a=V.reference(decoded)
        exact(a,ref[j:j+8])
        b=E.infer(a,net.window,None,net.trees,2,.5)
        exact(b,expected[j:j+8])
        for q,t,u in zip(decoded,a,b,strict=True):
            fast+=int(np.array_equal(net.kernel.nms(q.cpu().numpy()),t))
            np.testing.assert_array_equal(net.kernel.process(t,net.window,2,.5),u)
        total+=sum(map(len,b))
    C.save(target,dict(files=C.hashes([orig,corr,bundle/"manifest.json",d/"lock.json"]),ds=ds,version=version,
             seed=s,role=role,batch=8,torch=torch.__version__,gpu=torch.cuda.get_device_name(),reference=True,
             exact=True,nms_equal_images=fast,frames=len(expected),boxes=total))
    print("batch8 exact",ds,version,role,s,len(ref),total,fast,flush=True)

@torch.inference_mode()
def single(ds,version,arm,s,verify):
    receipt,path=paths(ds,version,arm,s)
    if verify:assert receipt.exists() and path.exists()
    d,_=folders(ds,version)
    kind=arm.split("_")[0]
    upstream=S.file(ds,version,"best",kind,s)
    original=C.readgz(upstream)
    engine=runner(ds,s,version,arm)
    compare_frames(ds,version,arm,s,kind,engine,original,d,upstream,receipt,path)

@torch.inference_mode()
def compare_frames(ds,version,arm,s,kind,engine,original,d,upstream,receipt,path):
    ref=S.as_rows(original)
    result=[];equal=0;changed=[];as_batch=0
    for f,t in zip(original["frames"],ref,strict=True):
        im=get(ds,f["name"])
        x=V.tensor([im],ds,"cuda:0")
        if kind=="v1":
            torch.testing.assert_close(engine.tensor([im]),x,rtol=0,atol=0)
            a=V1.Detector.forward(engine,x)[0]
            pred=engine.forward(x)[0]
            out=engine.predict([im],.25)[0]
        else:
            torch.testing.assert_close(engine.tensor(im),x,rtol=0,atol=0)
            raw=engine.decode(x)
            torch.testing.assert_close(raw,engine.compute(x),rtol=0,atol=0)
            y=V.reference(raw)[0]
            a=E.infer([y],engine.window,None,engine.trees,2,.5)[0] if kind=="joint" else y
            b=engine.kernel.nms(raw[0].cpu().numpy())
            pred=engine.forward(x)
            np.testing.assert_array_equal(pred,engine.kernel.process(b,engine.window,2,.5) if kind=="joint" else b)
            out=engine.predict(im,.25)
        np.testing.assert_array_equal(out,V.original(pred,ds,.25))
        if np.array_equal(pred,a):equal+=1
        else:changed.append(dict(name=f["name"],fast=len(pred),reference=len(a)))
        as_batch+=int(np.array_equal(pred,t))
        result.append(pred)
    assert len(result)==len(original["frames"])
    model_id=hashlib.sha256(f"{C.sha(d/'lock.json')}:{arm}:{s}".encode()).hexdigest()
    r=S.from_rows(original,result,model_id,f"deployment_{ds}_{version}_{arm}_{s}",original["sha256"])
    path.parent.mkdir(exist_ok=True,parents=True)
    dump_records(path,r)
    C.save(receipt,dict(files=C.hashes([path,upstream,d/"lock.json"]),dataset=ds,version=version,s=s,arm=arm,
        frames=len(ref),boxes=sum(map(len,result)),batch8_equal=as_batch,reference_equal=equal,
        same_backend_nms_exact=not changed,different_images=changed,original_xyxy_exact=True))
    print("single",ds,version,arm,s,"NMS",equal,len(ref),"as batch8",as_batch,flush=True)

def summarize(ds,version):
    out,store=folders(ds,version)
    official,folder=S.paths(ds,version)
    a=C.load(official/"result.json")
    b=C.load(official/"best.json")
    raw=C.readgz(S.baseline(ds,"r0",42,"best"))
    ids,counts=ST.design(raw)
    assert ids==b["sources"]
    signed=[out/"lock.json",official/"best.json",official/"result.json"]
    for s in C.SEEDS:
        for role in S.ROLES:
            p=out/"batch8"/f"{role}_s{s}.json"
            z=C.load(p)
            assert z["exact"] and z["frames"]==len(raw["frames"])
            C.check(z["files"]);signed.append(p)
    with np.load(folder/"best/curves.npz",allow_pickle=False) as z:
        controls={arm:{k:z[arm+"_"+k] for k in ST.KEYS} for arm in ("r0","v1","joint")+(("flat",) if version=="rare" else ())}
    details={};curves={}
    for arm in ARMS:
        res=[];parts=[];same=True
        for s in seeds(ds,arm):
            p,path=paths(ds,version,arm,s)
            signed.extend([p,path])
            rec=C.load(p)
            C.check(rec["files"])
            same=bool(same and rec["same_backend_nms_exact"])
            r=C.readgz(path)
            assert r["seed"]==s and ST.EF.identity(raw)==ST.EF.identity(r)
            q,w=ST.calculate(r,counts)
            res.append(q);parts.append(w)
        y=ST.stack(res)
        curves[arm]=y
        delta=ST.compare(y,controls[arm.split("_")[0]],ids)
        within=all(delta[k]["value"]>=-.20 for k in METRICS)
        details[arm]=dict(seeds=seeds(ds,arm),mean=ST.means(parts),exact_reference=same,individual=parts,
              diff_vs_own_batch8=delta,within_precision=within,scores={k:v[:,0].tolist() for k,v in y.items()})
        print(ds,arm,[round(y[k][:,0].mean(),4) for k in METRICS],same,within,flush=True)
    contrasts={};adequate={}
    for m in V.MODES:
        key="joint_"+m
        source={"r0":curves["r0_"+m],"v1":curves["v1"]}
        if version=="rare":source["flat"]=controls["flat"]
        comparisons={"joint_minus_"+u:ST.compare(curves[key],w,ids) for u,w in source.items()}
        contrasts[m]=comparisons
        verdict=ST.decide(ds,version,comparisons,a["budgets"]["hit"])
        tests=dict(meets_single=verdict["accepted"],meets_official=a["decision"]["accepted"],
             same_nms=details[key]["exact_reference"],within_precision=details[key]["within_precision"])
        adequate[m]=dict(tests=tests,eligible=all(tests.values()),decision=verdict)
    npz=store/"curves.npz"
    C.save_np(npz,**{arm+"_"+key:value for arm,table in curves.items() for key,value in table.items()})
    C.save(out/"summary.json",dict(dataset=ds,version=version,batch=1,source=ids,readouts=details,
       contrasts=contrasts,eligibility=adequate,inputs=C.hashes([npz,*signed])))
    print(ds,version,"eligible",[(k,v["eligible"]) for k,v in adequate.items()],flush=True)

if __name__=="__main__":
    C.guard();torch.set_num_threads(2);cv2.setNumThreads(1)
    action,version=sys.argv[1:3]
    assert action in ("lock","batch","single","run","summarize","verify")
    for ds in sys.argv[3:] or S.T.DS:
        if action=="lock":lock(ds,version);continue
        if not checked(ds,version):
            print(ds,"training-only stop");continue
        if action in ("run","batch","verify"):
            for role in S.ROLES:
                for s in C.SEEDS:
                    batch(ds,version,role,s)
                    gc.collect();torch.cuda.empty_cache()
        if action in ("run","single","verify"):
            for arm in ARMS:
                for s in seeds(ds,arm):
                    single(ds,version,arm,s,action=="verify")
                    gc.collect();torch.cuda.empty_cache()
        if action in ("run","summarize","verify"):summarize(ds,version)
