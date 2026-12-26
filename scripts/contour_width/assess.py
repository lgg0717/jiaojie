"""Evaluate native and calibrated outputs of the fixed-width 160-epoch baseline."""
from scripts.contour_width import train as T
from scripts.contour_width.train import (ROOT,RUNS,sys,np,torch,Path,hashlib,SEEDS,DATA,ROLES,signed,put,
                      read_json,digest,timestamp,profile_model,NC,OUT,D,load_checkpoint)
from scripts.contour_factor import assess as F
from scripts.contour_factor.assess import (S,V,metrics,joint,summarize,raw,cv2,gc_capture,dataset,patch)
import json

STORE=RUNS/"contour_width_input"
LOCK=OUT/"evaluation_lock.json"
ARMS=("native","calibrated")


def sources():
    names=[Path(__file__),Path(T.__file__),T.LOCK,T.DOC,F.LOCK,Path(F.__file__),Path(D.__file__)]
    return {**F.sources(),**signed(names)}


def lock():
    assert not LOCK.exists() and not STORE.exists() and not any(T.folder(*t).exists() for t in T.ORDER)
    T.verify_lock()
    for ds in DATA:
        for s in SEEDS: F.build(ds,s)
        for role in ROLES:
            for k in ("off","main"):V.weighted(ds,"flat",k,role)
    put(LOCK,dict(created=timestamp(),files=sources(),seeds=SEEDS,roles=ROLES,arms=ARMS,
        order=T.ORDER,independent_seeds=True,replicates=5000,selection="all_class_map"))
    print(digest(LOCK),flush=True)


def folder(ds,s,role):
    assert ds in DATA and s in SEEDS and role in ROLES
    return STORE/T.folder(ds,s).name/role


def checked(ds,s,role):
    p=folder(ds,s,role)
    q=read_json(p/"audit.json")
    meta=T.checked(ds,s)
    assert q["lock"]==digest(LOCK) and q["weight"]==meta[role+"_sha256"] and q["source"]==digest(T.receipt(ds,s))
    assert q["role"]==role and q["epoch"]==(meta["selection"] if role=="best" else T.EPOCHS)
    assert q["files"]==signed([p/k for k in ("evidence.npz","native.json.gz","native_metrics.json")])
    r=S.records(p/"native.json.gz")
    assert r["sha256"]==q["weight"] and r["epoch"]==q["epoch"] and r["seed"]==s and r["dataset"]==ds
    assert S.identity(r)==S.identity(S.archive(ds,s,role))
    return r,q


@torch.inference_mode()
def capture(ds,s,role):
    p=folder(ds,s,role)
    if (p/"audit.json").is_file(): return checked(ds,s,role)
    meta=T.checked(ds,s)
    w=T.folder(ds,s)/f"weights/{role}.pt"
    args=S.settings(ds,w)
    base=S.archive(ds,s,role)
    assert args==dict(base["arguments"],model=str(w))
    net=load_checkpoint(w,device="cpu",fuse=False)[0].float().eval()
    assert net.yaml["steel_architecture"]=="r1m" and net.model[-1].nc==NC[ds]
    assert getattr(net.model[-1].dfl,"mode","base")=="base" and profile_model(net)==T.cost(ds)
    del net
    p.mkdir(parents=True,exist_ok=False)
    v=S.Capture(ds,"base",args=args.copy(),save_dir=p)
    cache=ROOT/f"data/{ds}/labels/{S.NAMES[ds]}.cache"
    before=digest(cache) if cache.is_file() else None
    old=dataset.YOLODataset.cache_labels
    def memory(self,path):
        assert Path(path).resolve()==cache
        z=old(self,path)
        z.setdefault("version",dataset.DATASET_CACHE_VERSION)
        assert z["version"]==dataset.DATASET_CACHE_VERSION
        return z
    started=timestamp()
    with patch("ultralytics.data.dataset.save_dataset_cache_file",side_effect=lambda *a,**kw:None), \
         patch.object(dataset.YOLODataset,"cache_labels",gc_capture.in_memory_version if ds=="gc10" else memory):
        v(model=str(w))
    assert before==(digest(cache) if cache.is_file() else None)
    epoch=meta["selection"] if role=="best" else T.EPOCHS
    r=dict(dataset=ds,name=w.parent.parent.name,seed=s,role=role,names=base["names"],mode="base",sha256=digest(w),
           epoch=epoch,arguments=args,iou_thresholds=v.iouv.tolist(),frames=v.frames,native_ap=v.metrics.box.all_ap.tolist())
    assert S.identity(r)==S.identity(base) and r["iou_thresholds"]==base["iou_thresholds"]
    z=summarize(r)
    assert z["max_native_ap_error"]<1e-7
    obs={k:np.concatenate(a) for k,a in v.obs.items()}
    assert all(len(a)==D.SIZES[ds][1] and np.isfinite(a).all() for a in obs.values())
    with (p/"evidence.npz").open("xb") as f: np.savez_compressed(f,**obs)
    S.dump_records(p/"native.json.gz",r)
    put(p/"native_metrics.json",z)
    put(p/"audit.json",dict(lock=digest(LOCK),role=role,weight=digest(w),epoch=epoch,source=digest(T.receipt(ds,s)),
        started=started,finished=timestamp(),cache_unchanged=True,native_nms_identical=True,
        files=signed([p/k for k in ("evidence.npz","native.json.gz","native_metrics.json")])))
    print(timestamp(),ds,s,role,epoch,digest(w),flush=True)
    return checked(ds,s,role)


def analysis(ds,verify):
    arrays={k:{role:[] for role in ROLES} for k in ARMS}
    extra={k:{role:[] for role in ROLES} for k in ARMS}
    records=[];costs={}
    for s in SEEDS:
        fn,cost,artifact=F.build(ds,s)
        a,b=T.cost(ds)
        costs[str(s)]=dict(native=[a,b],calibrated=[a+cost["parameters"],b+cost["ops"]])
        for role in ROLES:
            p=folder(ds,s,role)
            r,q=checked(ds,s,role)
            with np.load(p/"evidence.npz",allow_pickle=False) as archive: obs=dict(archive)
            for arm in ARMS:
                if arm=="native":
                    u,z=metrics.metric_record(r,raw(obs),q["weight"],r["name"])
                    assert z["groups"]==read_json(p/"native_metrics.json")["groups"]==summarize(r)["groups"]
                    assert all(a["boxes"]==b["boxes"] and a["classes"]==b["classes"] and a["scores"]==b["scores"]
                               for a,b in zip(r["frames"],u["frames"],strict=True))
                else:
                    tag=hashlib.sha256(joint.serial([r["sha256"],artifact,digest(LOCK)])).hexdigest()
                    u,z=metrics.metric_record(r,fn(obs),tag,r["name"]+"_calibrated")
                    if verify: assert all((p/t).is_file() for t in ("calibrated.json.gz","calibrated_metrics.json"))
                    S.dump_records(p/"calibrated.json.gz",u)
                    put(p/"calibrated_metrics.json",z)
                values,_=metrics.curves(u,z)
                arrays[arm][role].append(values)
                extra[arm][role].append(dict(z,names=r["names"]))
                print(timestamp(),ds,s,role,arm,values[0].round(4).tolist(),flush=True)
            records.append(dict(seed=s,role=role,epoch=q["epoch"],artifact=artifact,weight=q["weight"],
              files=signed([p/k for k in ("calibrated.json.gz","calibrated_metrics.json","audit.json")])))
    out=OUT/ds;out.mkdir(exist_ok=True,parents=True)
    scores={};contrasts={};results={}
    for role in ROLES:
        values={arm:np.stack(x[role]) for arm,x in arrays.items()}
        for arm in ARMS:
            a=values[arm]
            assert a.shape==(3,5001,2) and np.isfinite(a).all()
            key=V.write_array(out/f"{arm}_{role}.npy",a,verify)
            results.setdefault(arm,{})[role]=dict(curves=key,groups=V.extended(extra[arm][role]))
        for arm in ("off","main"):values[arm]=V.weighted(ds,"flat",arm,role)
        f=F.OUT/ds/"compact"
        assert digest(f/f"off_{role}.npy")==read_json(f/"results.json")["arms"]["off"][role]["curves"]
        values["compact_plain"]=np.load(f/f"off_{role}.npy",allow_pickle=False)
        scores[role]={k:joint.compare(v) for k,v in values.items()}
        pairs=(("main","native"),("main","calibrated"),("off","native"),("calibrated","native"),("compact_plain","native"))
        contrasts[role]={a+"_minus_"+b:joint.compare(values[a],values[b]) for a,b in pairs}
    put(out/"summary.json",dict(dataset=ds,lock=digest(LOCK),records=records,scores=scores,comparisons=contrasts,
        budgets=costs,results=results,compact_comparator=digest(F.OUT/ds/"compact/results.json"),readout=ARMS))
    print(ds,[(k,round(z["slender"]["value"],3),round(z["all"]["value"],3)) for k,z in contrasts["best"].items()])


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2);cv2.setNumThreads(1)
    action=sys.argv[1]
    if action=="lock": lock()
    else:
        assert action in ("capture","run","verify") and read_json(LOCK)["files"]==sources()
        for ds in DATA:
            if action=="capture":
                for part in D.PARTS[ds]: D.split(ds,part)
                for s in SEEDS:
                    for role in ROLES: capture(ds,s,role)
            else: analysis(ds,action=="verify")
