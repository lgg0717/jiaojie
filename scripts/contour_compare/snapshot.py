"""Read-only detector weights. Store FP32 unlabelled observations apart from validation annotations."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="1")
from scripts.contour_gc import protocol as gc
from scripts.contour_gc.protocol import (ROOT,RUNS,SEEDS,ROLES,signed,Path,sys,np,yaml,digest,read_json,history,put)
from scripts.contour.source import (CaptureValidator,collect,identity,profile_model,load_checkpoint,
                                    records,dump_records,relocated,torch,timestamp,summarize)
from scripts.sensitivity import joint
from scripts.status import METRIC
from collections import defaultdict
from unittest.mock import patch
import json

OUT=ROOT/"reports/contour_compare"
STORE=RUNS/"contour_compare_source"
DOC=OUT/"强对照预设.md"
INPUT={"neu":((672,672),(16,16,656,656),(200,200),144,331),
       "gc10":(gc.SHAPE,gc.WINDOW,gc.SIZE,230,349)}
COST={"neu":(2591010,6504960000),"gc10":gc.REFERENCE}
NAMES={"neu":"val","gc10":"valid"}


def name(ds,model,s):
    assert ds in INPUT and s in SEEDS
    if model=="r0": return f"{ds}_r0_s{s}"
    assert ds=="gc10" and model=="flat"
    return f"flat_gc10_recovery_s{s}"


def archive(ds,s,role):
    assert role in ROLES
    path=RUNS/name(ds,"r0",s)
    r=relocated(records(path/joint.FOLDER[role]/"predictions.json.gz"))
    a=read_json(path/"record.json")
    assert r["sha256"]==a[role+"_sha256"]==digest(path/f"weights/{role}.pt")
    assert r["dataset"]==ds and r["mode"]=="base" and r["seed"]==s
    return r


def settings(ds,path):
    # Reconstruct the evaluation recipe from live config and explicit protocol constants only.
    cfg=ROOT/f"configs/{ds}.yaml"
    d=yaml.safe_load(cfg.read_text("utf-8-sig"))
    assert Path(d["path"]).resolve()==ROOT/"data"/ds and d["val"]=="images/"+NAMES[ds] and "test" not in d
    assert d["train"]=="images/train" and not any((ROOT/"data"/ds/d["val"]).glob("*.npy"))
    return dict(model=str(path),data=str(cfg),mode="val",split="val",task="detect",imgsz=640,device="0",
                batch=8,rect=True,workers=0,plots=False,save_json=False,verbose=False,conf=.001,iou=.7,
                max_det=300,quantize=32,channels_last=False,augment=False)


def sources(ds,model):
    ps=[Path(__file__),Path(gc.__file__),DOC,ROOT/f"configs/{ds}.yaml",ROOT/"scripts/evaluate.py",
        ROOT/"scripts/contour/source.py",ROOT/"scripts/handoff/replay_local.py",ROOT/"scripts/metrics.py",
        ROOT/"scripts/mechanism.py",ROOT/"scripts/subspace/diagnose.py",ROOT/"models/contour/evidence.py",
        ROOT/"models/regression.py",ROOT/"scripts/sensitivity/joint.py",ROOT/"reports/contour/study_lock.json",
        ROOT/"reports/contour/decision.json",ROOT/"reports/contour/验证预设.md",
        *[ROOT/".venv/Lib/site-packages/ultralytics"/p for p in ("engine/validator.py","utils/nms.py",
            "models/yolo/detect/val.py","data/base.py","data/dataset.py","data/augment.py","utils/metrics.py")]]
    if ds=="gc10": ps.extend([gc.REF,gc.DOC])
    if model=="flat":
        ps.extend([gc.OUT/"recovery_lock.json",gc.OUT/"fit_lock.json",gc.OUT/"fitted.json",
                   *[gc.OUT/f"student_s{s}.json" for s in SEEDS]])
    for s in SEEDS:
        z=RUNS/name(ds,model,s)
        ps.extend(z/q for q in ("record.json","results.csv","weights/best.pt","weights/last.pt"))
        r=RUNS/name(ds,"r0",s)
        ps.extend(r/joint.FOLDER[role]/file for role in ROLES for file in ("metrics.json","predictions.json.gz"))
    return signed(ps)


def lockfile(ds,model):
    name(ds,model,42)
    return OUT/f"{ds}_{model}_source_lock.json"


def lock(ds,model):
    f=lockfile(ds,model)
    assert not f.exists() and not any((STORE/name(ds,model,s)).exists() for s in SEEDS)
    assert read_json(ROOT/"reports/contour/decision.json")["status"]=="neu_supported"
    if ds=="gc10":
        gc.baseline("best")
        assert gc.split("valid")[1]==read_json(gc.REF)["splits"]["valid"]
    for s in SEEDS:
        if model=="flat":
            from scripts.contour_gc.recover import inspect
            inspect(s)
        for role in ROLES:
            r=archive(ds,s,role)
            args=settings(ds,RUNS/name(ds,model,s)/f"weights/{role}.pt")
            assert args==dict(r["arguments"],model=args["model"])
    put(f,dict(files=sources(ds,model),dataset=ds,model=model,seeds=SEEDS,roles=ROLES,
               window=INPUT[ds][1],created=timestamp(),test_access=False,cr7_access=False))
    print(digest(f),flush=True)


class Capture(CaptureValidator):
    def __init__(self,ds,mode,**kwargs):
        self.obs=defaultdict(list)
        self.shape,self.window,self.original,_,_=INPUT[ds]
        super().__init__(ds,mode,**kwargs)

    def postprocess(self,preds):
        x=self.current["img"]
        assert tuple(x.shape[-2:])==self.shape and x.dtype==torch.float32
        a,b,w,h=self.window
        for size,pad in zip(self.current["ori_shape"],self.current["ratio_pad"],strict=True):
            assert tuple(size)==self.original and tuple(pad[1])==(a,b),(size,pad)
            np.testing.assert_allclose(pad[0],((h-b)/size[0],(w-a)/size[1]),rtol=0,atol=1e-7)
        obs,keep=collect(x,preds,self.window)
        for k,t in obs.items(): self.obs[k].append(t.cpu().numpy())
        actual=super().postprocess(preds)
        for det,raw in zip(actual,keep,strict=True):
            for l,r in zip((det["bboxes"],det["conf"],det["cls"]),(raw[:,:4],raw[:,4],raw[:,5]),strict=True):
                torch.testing.assert_close(l,r,rtol=0,atol=0)
        return actual


def confirm(ds,model,s,role):
    label=name(ds,model,s)
    path=STORE/label/role
    r=read_json(path/"audit.json")
    assert r["lock"]==digest(lockfile(ds,model)) and r["role"]==role and r["seed"]==s
    assert r["weight"]==digest(RUNS/label/f"weights/{role}.pt")
    assert r["files"]=={q:digest(path/q) for q in ("evidence.npz","metrics.json","predictions.json.gz")}
    a=records(path/"predictions.json.gz")
    assert a["sha256"]==r["weight"] and a["name"]==label and a["dataset"]==ds
    assert a["arguments"]==settings(ds,RUNS/label/f"weights/{role}.pt")
    assert identity(a)==identity(archive(ds,s,role))
    return a,r


def observed(ds,model,s,role):
    r,audit=confirm(ds,model,s,role)
    path=STORE/r["name"]/role
    with np.load(path/"evidence.npz",allow_pickle=False) as f: x=dict(f)
    assert len(x["count"])==len(r["frames"]) and np.all(x["window"]==INPUT[ds][1])
    for i,frame in enumerate(r["frames"]):
        rows=x["native"][i,:x["count"][i]]
        np.testing.assert_array_equal(rows[:,:4],np.asarray(frame["boxes"]).reshape(-1,4))
        np.testing.assert_array_equal(rows[:,4],frame["scores"])
        np.testing.assert_array_equal(rows[:,5],frame["classes"])
    return r,audit,x


@torch.inference_mode()
def capture(ds,model,s,role):
    label=name(ds,model,s)
    folder=RUNS/label
    weights=folder/f"weights/{role}.pt"
    dest=STORE/label/role
    if (dest/"audit.json").is_file(): return confirm(ds,model,s,role)
    base=archive(ds,s,role)
    meta=read_json(folder/"record.json")
    assert meta["status"]=="completed" and meta[role+"_sha256"]==digest(weights)
    mode=meta["spec"]["loss"]
    cfg=settings(ds,weights)
    assert cfg==dict(base["arguments"],model=cfg["model"])
    net=load_checkpoint(weights,device="cpu",fuse=False)[0].float().eval()
    assert getattr(net.model[-1].dfl,"mode","base")==mode and net.model[-1].nc==len(base["names"])
    assert net.yaml["steel_architecture"]==("section" if model=="flat" else "r0")
    n,ops=profile_model(net)
    ops+=51200 if mode=="span" else 0
    assert (n,ops)==(gc.DETECTOR if model=="flat" else COST[ds])
    assert all(t.isfinite().all() for t in net.state_dict().values())
    del net
    rows=history(folder)
    at=max((float(r[METRIC]),i+1) for i,r in enumerate(rows))[1]
    if model=="flat": assert meta["selection"]==at
    epoch=at if role=="best" else len(rows)
    dest.mkdir(parents=True,exist_ok=False)
    started=timestamp()
    validator=Capture(ds,mode,args=cfg.copy(),save_dir=dest)
    # If labels are not cached in the migrated copy, suppress only the cache file write.
    with patch("ultralytics.data.dataset.save_dataset_cache_file",side_effect=lambda *a,**kw: None):
        validator(model=str(weights))
    expected=INPUT[ds]
    assert len(validator.frames)==expected[3] and sum(len(f["truth"]) for f in validator.frames)==expected[4]
    r=dict(name=label,dataset=ds,seed=s,names=base["names"],mode=mode,sha256=digest(weights),
           role=role,epoch=epoch,arguments=cfg,iou_thresholds=validator.iouv.tolist(),frames=validator.frames,
           native_ap=validator.metrics.box.all_ap.tolist())
    assert identity(r)==identity(base) and r["iou_thresholds"]==base["iou_thresholds"]
    z=summarize(r)
    assert z["max_native_ap_error"]<1e-7
    if model=="r0":
        assert z["groups"]==read_json(folder/joint.FOLDER[role]/"metrics.json")["groups"]
        for a,b in zip(base["frames"],r["frames"],strict=True):
            assert all(a[k]==b[k] for k in ("classes","scores","boxes","ious"))
    obs={k:np.concatenate(z) for k,z in validator.obs.items()}
    assert all(len(v)==expected[3] and np.isfinite(v).all() for v in obs.values())
    with (dest/"evidence.npz").open("xb") as f: np.savez_compressed(f,**obs)
    dump_records(dest/"predictions.json.gz",r)
    put(dest/"metrics.json",z)
    put(dest/"audit.json",dict(lock=digest(lockfile(ds,model)),role=role,seed=s,weight=r["sha256"],epoch=epoch,
         parameters=n,ops=ops,started=started,finished=timestamp(),archived_exact=model=="r0",raw_nms_identical=True,
         files={q:digest(dest/q) for q in ("evidence.npz","metrics.json","predictions.json.gz")}))
    return confirm(ds,model,s,role)


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    action,ds,model=sys.argv[1:]
    torch.set_num_threads(2)
    if action=="lock": lock(ds,model)
    else:
        assert action in ("capture","verify")
        f=lockfile(ds,model)
        assert read_json(f)["files"]==sources(ds,model)
        for s in SEEDS:
            for role in ROLES:
                if action=="capture": capture(ds,model,s,role)
                r,a,_=observed(ds,model,s,role)
                z=read_json(STORE/r["name"]/role/"metrics.json")
                assert z==json.loads(json.dumps(summarize(r),allow_nan=False))
                print(timestamp(),r["name"],role,a["epoch"],a["weight"],flush=True)
