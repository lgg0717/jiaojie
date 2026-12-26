"""End-to-end replay from source images. Never reuse a batch-eight AP for batch one."""
from scripts.steel_unified.package import T,B,OUT,RUN,C,Path,sys,K,U,A,np,torch,DS,V,R,N,folder
from scripts.steel_v2 import latency as L
from models.steel_v2 import spatial as W,compiler as J
import gc
MODES=(*V.MODES,"spatial_nhwc","spatial_mixed")
TAGS=(*("r0_"+m for m in V.MODES),"v1_fast","v1_input","v2_spatial","v2_fp32",*MODES)
DOC=OUT/"部署预设.md"
LOCK=OUT/"deploy_lock.json"
DEST=OUT/"deploy"
STORE=RUN/"deploy"
def sources():
    from scripts.steel_unified import package
    f=[Path(m.__file__) for m in (R,N,L,W,J,V,V.native,package,A.OLD)]
    f.extend([J.SOURCE,*N.FILES,N.checked(),Path(__file__),DOC,B.LOCK,V.native.dest()/V.native.LIB])
    for d in DS:
        p,z=A.folders(d,"flat")
        C.check(C.load(p/"summary.json")["inputs"])
        f.extend([p/"summary.json",z/"curves.npz",RUN/d/"best/curves.npz"])
        for role in B.S.ROLES:
            a=OUT/d/(role+".json")
            obj=C.load(a)
            assert obj["decision"]["accepted"] or role=="last"
            C.check(obj["files"])
            f.append(a)
        for s in C.SEEDS:
            p=OUT/d/f"probe{s}.json"
            C.check(C.load(p)["sources"])
            f.append(p)
            f.extend(folder(d,s)/q for q in ("manifest.json",*R.FILES))
        f.extend([C.ROOT/k for k in A.sources(d,"flat")])
    return f
def check():
    assert C.load(LOCK)["modes"]==list(MODES)
    C.check(C.load(LOCK)["files"])
    assert B.permit()==R.CONFIG
def receipt(d,m,s):
    return DEST/d/m/f"s{s}.json",STORE/d/m/f"s{s}.json.gz"
@torch.inference_mode()
def predict(d,m,s,verify):
    p,f=receipt(d,m,s)
    if verify:assert p.is_file() and f.is_file()
    source=B.S.check_reference(d,s,"best")
    net=R.Detector(folder(d,s),L.GPU,m,True,True)
    pred=[];changed=[];nms_changed=[];raw_count=0
    for rec in source["frames"]:
        im=A.get(d,rec["name"])
        x=V.tensor([im],d,L.GPU)
        torch.testing.assert_close(x,net.tensor(im),rtol=0,atol=0)
        y=net.decode(x)
        torch.testing.assert_close(y,net.compute(x),rtol=0,atol=0)
        assert torch.equal(net.small,B.thumb(x,net.window))
        native=V.reference(y)
        mini=net.small.cpu().numpy()
        t=U.update(native,net.window,mini,net.prior,net.trees)
        orig=U.E.apply(native,net.window,t,**R.CONFIG)[0]
        if not np.array_equal(net.fast.nms(y[0].cpu().numpy()),native[0]):nms_changed.append(rec["name"])
        raw_count+=len(native[0])
        actual=net.forward(x)
        np.testing.assert_array_equal(net.predict(im,.25),V.original(actual,d,.25))
        if not np.array_equal(orig,actual):changed.append(rec["name"])
        pred.append(actual)
    B.dump(f,source,pred)
    C.save(p,dict(dataset=d,seed=s,backend=m,lock=C.sha(LOCK),frames=len(pred),before=raw_count,
        after=sum(map(len,pred)),nms_changed=nms_changed,reference_changed=changed,
        files=C.hashes([f,folder(d,s)/"manifest.json"])))
    print(C.stamp(),d,m,s,len(pred),len(nms_changed),len(changed),flush=True)
def rawmode(m):return m.replace("spatial_","")
def summary(d):
    original=C.load(OUT/d/"best.json")
    base=A.folders(d,"flat")[1]/"curves.npz"
    ref=B.curves(RUN/d/"best/curves.npz","unified")
    report={};signed=[OUT/d/"best.json",base,LOCK,RUN/d/"best/curves.npz"]
    vals={}
    for m in MODES:
        paths=[]
        for s in C.SEEDS:
            p,f=receipt(d,m,s)
            z=C.load(p)
            assert z["lock"]==C.sha(LOCK)
            C.check(z["files"])
            signed.extend([p,f]);paths.append(f)
        names,a,details=B.measure(d,paths)
        old=B.S.paths(d,"flat")[1]/"best/curves.npz"
        bs=dict(r0=B.curves(base,"r0_"+rawmode(m)),v1=B.curves(base,"v1"),reference=ref,
            main_r0=B.curves(old,"r0"),main_v1=B.curves(old,"v1"),v2=B.curves(base,"joint_"+rawmode(m)))
        comp={k:B.ST.compare(a,t,names) for k,t in bs.items()}
        test=B.decide(d,comp,original["worst"])
        vs_main=B.decide(d,dict(r0=comp["main_r0"],v1=comp["main_v1"]),original["worst"])
        tests=dict(batch1=test["accepted"],vs_official=vs_main["accepted"],
                   accuracy=all(comp["reference"][k]["value"]>=-.20 for k in A.METRICS))
        report[m]=dict(eligible=all(tests.values()),tests=tests,results=details,comparisons=comp,decision=test,vs_main=vs_main)
        vals.update({m+"_"+k:v for k,v in a.items()})
        print(d,m,tests,[round(float(a[k][:,0].mean()),4) for k in A.METRICS],flush=True)
    f=STORE/d/"curves.npz"
    C.save_np(f,**vals)
    C.save(DEST/d/"summary.json",dict(files=C.hashes([f,*signed]),modes=report,batch=1,lock=C.sha(LOCK)))
def draws(ds):
    rng=np.random.default_rng(L.RANDOM+11)
    items=[x+"."+y for x in L.TASKS for y in TAGS]
    return [(n,rng.permutation(items).tolist()) for n in A.I.samples(ds,L.WARMUP+L.NTEST,L.RANDOM)]
def engines(d,s):
    v1=A.OLD.FastDetector(A.prior(d,s),L.GPU,graph_batch=1)
    f={"r0_"+m:A.base_runner(d,s,m) for m in V.MODES}
    b=A.P.folder(d,s,"flat")
    f.update(v2_spatial=W.Detector(b,L.GPU,"mixed",True,True),v2_fp32=V.Detector(b,L.GPU,"fp32",True,True))
    f.update({m:R.Detector(folder(d,s),L.GPU,m,True,True) for m in MODES})
    pairs=dict(v1_fast=(lambda x:v1.forward(x)[0],lambda im:v1.predict([im],.25)[0]),
               v1_input=(lambda x:v1.forward(x)[0],lambda im:V.original(v1.forward(f["fp32"].tensor(im))[0],d,.25)))
    pairs.update({n:(obj.forward,obj.predict) for n,obj in f.items()})
    return {task+"."+name:fn[i] for i,task in enumerate(L.TASKS) for name,fn in pairs.items()}
def timing(d,verify):
    paths=[];tables=[]
    for s in C.SEEDS:
        p=DEST/d/f"time{s}.json"
        paths.append(p)
        if not p.exists():
            assert not verify
            torch.cuda.reset_peak_memory_stats()
            z=L.sample(d,L.GPU,engines(d,s),draws(d),TAGS,())
            C.save(p,dict(lock=C.sha(LOCK),dataset=d,seed=s,**z))
            gc.collect();torch.cuda.empty_cache()
        r=C.load(p)
        assert r["lock"]==C.sha(LOCK) and r["dataset"]==d and r["seed"]==s
        assert r["cv_threads"]==1 and r["cpu_threads"]==2 and r["batch"]==1
        for (name,o),row in zip(draws(d)[L.WARMUP:],r["measurements"],strict=True):
            assert name==row["name"] and o==row["order"] and set(o)==set(row["ms"])==set(row["counts"])
            assert all(t>0 and np.isfinite(t) for t in row["ms"].values())
        table={task:{k:L.distribution([row["ms"][task+"."+k] for row in r["measurements"]]) for k in TAGS} for task in L.TASKS}
        tables.append(table)
        print(d,s,{k:round(float(t["median"]),3) for k,t in table["bgr"].items()},flush=True)
    agg={q:{k:{key:np.median([x[q][k][key] for x in tables]) for key in tables[0][q][k]} for k in TAGS} for q in L.TASKS}
    C.save(DEST/d/"timing.json",dict(lock=C.sha(LOCK),files=C.hashes(paths),by_seed=tables,aggregate=agg))
def decision():
    reports={};paths=[]
    for d in DS:
        a,b=[DEST/d/(q+".json") for q in ("summary","timing")]
        for p in (a,b):
            C.check(C.load(p)["files"])
            paths.append(p)
        reports[d]=(C.load(a)["modes"],C.load(b)["aggregate"]["bgr"])
    feasible=[m for m in MODES if all(reports[d][0][m]["eligible"] for d in DS)]
    avg={m:np.mean([reports[d][1][m]["median"] for d in DS]) for m in feasible}
    chosen=min(feasible,key=avg.get) if feasible else None
    C.save(DEST/"decision.json",dict(lock=C.sha(LOCK),files=C.hashes(paths),eligible=feasible,mean_ms=avg,chosen=chosen))
    print("selected",chosen,avg,flush=True)
if __name__=="__main__":
    T.init()
    task=sys.argv[1]
    if task=="lock":
        assert not DEST.exists() and not STORE.exists()
        C.lock(LOCK,sources(),modes=MODES,tags=TAGS,warmup=L.WARMUP,test_frames=L.NTEST,seeds=C.SEEDS,config=R.CONFIG)
    else:
        assert task in ("run","timing","accuracy","verify","review")
        check()
        if task in ("accuracy","run","verify","review"):
            for d in DS:
                if task!="review":
                    for m in MODES:
                        for s in C.SEEDS:
                            predict(d,m,s,task=="verify")
                            gc.collect();torch.cuda.empty_cache()
                summary(d)
        if task!="accuracy":
            for d in DS:timing(d,task in ("verify","review"))
            decision()
