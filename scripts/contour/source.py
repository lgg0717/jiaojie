"""Capture a frozen student's ordinary validation pass and unlabelled inference inputs, once."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="2")
import gzip
import json
import io
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict
from scripts.evaluate import CaptureValidator, foreground_replay
from scripts.train import torch, yaml, timestamp
from scripts.status import ROOT, RUNS, read_json, digest
from scripts.metrics import load_run, summarize
from scripts.mechanism import identity
from scripts.handoff.replay_local import relocated
from scripts.sensitivity.decision import validate_protocol
from scripts.crossfit.folds import put
from scripts.subspace.diagnose import profile_model
from models.contour.evidence import collect
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.models.yolo.detect import DetectionValidator

OUT = ROOT/"reports/contour"
STORE = RUNS/"contour_source"
SEEDS = (42,43,44)
ROLES = ("best","last")


def student(seed):
    assert seed in SEEDS
    return f"xr_neu_flat_s{seed}"


def paths():
    sources = [Path(__file__), ROOT/"scripts/contour/__init__.py", ROOT/"models/contour/evidence.py",
               ROOT/"scripts/handoff/replay_local.py", ROOT/"scripts/evaluate.py", ROOT/"scripts/metrics.py",
               ROOT/"scripts/subspace/diagnose.py", ROOT/"configs/neu.yaml", ROOT/"configs/protocol/r0_five_seed.yaml",
               ROOT/"reports/protocol/r0_stats.json",ROOT/"scripts/sensitivity/joint.py",
               ROOT/"scripts/sensitivity/decision.py",ROOT/"scripts/bootstrap.py"]
    for seed in SEEDS:
        p = RUNS/student(seed)
        sources.extend(p/s for s in ("record.json","transfer.json","validation/metrics.json",
                       "validation/predictions.json.gz","weights/best.pt","weights/last.pt"))
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sources}


def source_spec(seed):
    p = RUNS/student(seed)
    meta = read_json(p/"record.json")
    original = relocated(load_run(student(seed)))
    base = relocated(load_run(f"neu_r0_s{seed}"))
    spec = meta["spec"]
    assert meta["readout"]=="flat" and meta["source"]==f"xp_neu_excess_s{seed}"
    assert meta["status"]=="completed" and meta["source_epochs"]==60 and meta["additional_updates"]==0
    assert spec["dataset"]=="neu" and spec["seed"]==seed and spec["architecture"]=="section"
    assert spec["parent_best"]==base["sha256"] and spec["loss"]=="span" and spec["parent_epochs"]==100
    assert spec["code_and_config"]["configs/neu.yaml"]==digest(ROOT/"archive/frozen/configs/neu.yaml")
    assert spec["splits"]==read_json(RUNS/f"neu_r0_s{seed}/record.json")["spec"]["splits"]
    assert identity(base)==identity(original) and len(original["frames"])==144
    for role in ROLES:
        assert meta[role+"_sha256"]==digest(p/f"weights/{role}.pt")
    assert meta["best_sha256"]==original["sha256"]
    assert {k:v for k,v in original["arguments"].items() if k!="model"}=={
        k:v for k,v in base["arguments"].items() if k!="model"}
    return meta,original


def dump_records(p,r):
    raw = json.dumps(r,allow_nan=False,separators=(",",":")).encode()
    data = gzip.compress(raw,compresslevel=3,mtime=0)
    if p.is_file():
        assert p.read_bytes()==data
    else:
        with p.open("xb") as f: f.write(data)


def records(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        return json.load(f)


class FrozenInput(CaptureValidator):
    def __init__(self,**kwargs):
        super().__init__("neu","span",**kwargs)
        self.obs = defaultdict(list)

    def postprocess(self,preds):
        shape = self.current["img"].shape[-2:]
        assert tuple(shape)==(672,672)
        # Extract without annotations, names, frame metadata or orientation labels.
        obs,kept = collect(self.current["img"],preds,(16,16,656,656))
        for k,t in obs.items(): self.obs[k].append(t.cpu().numpy())
        # Independent forward through the same NMS, then analysis-only TAL as in the frozen evaluator.
        native = super().postprocess(preds)
        for d,r in zip(native,kept,strict=True):
            for u,v in zip([d["bboxes"],d["conf"],d["cls"]],[r[:,:4],r[:,4],r[:,5]],strict=True):
                torch.testing.assert_close(u,v,rtol=0,atol=0)
        return native


def confirm(seed,role,manifest):
    assert role in ROLES
    p = STORE/student(seed)/role
    meta,orig = source_spec(seed)
    receipt = read_json(p/"audit.json")
    assert receipt["study"]==manifest and receipt["role"]==role and receipt["seed"]==seed
    assert receipt["weight"]==meta[role+"_sha256"]
    assert receipt["files"]=={n:digest(p/n) for n in ("evidence.npz","predictions.json.gz","metrics.json")}
    r = records(p/"predictions.json.gz")
    assert r["sha256"]==receipt["weight"] and identity(r)==identity(orig)
    assert r["arguments"]==dict(orig["arguments"],model=str(RUNS/student(seed)/f"weights/{role}.pt"))
    assert json.loads(json.dumps(summarize(r),allow_nan=False))==read_json(p/"metrics.json")
    return receipt


@torch.inference_mode()
def capture(seed,role,manifest):
    assert role in ROLES
    name = student(seed)
    p = STORE/name/role
    if (p/"audit.json").exists():
        return confirm(seed,role,manifest)
    meta,orig = source_spec(seed)
    weights = RUNS/name/f"weights/{role}.pt"
    args = dict(orig["arguments"],model=str(weights))
    assert args["quantize"]==32 and args["split"]=="val" and Path(args["data"])==ROOT/"configs/neu.yaml"
    cfg = yaml.safe_load(Path(args["data"]).read_text("utf-8-sig"))
    assert Path(cfg["path"])==ROOT/"data/neu" and cfg["val"]=="images/val" and "test" not in cfg
    net = load_checkpoint(weights,device=torch.device("cpu"),fuse=False)[0].float().eval()
    assert net.yaml["steel_architecture"]=="section" and net.model[-1].dfl.mode=="span"
    params,base_ops = profile_model(net)
    assert params==1863714 and all(torch.isfinite(t).all() for t in net.state_dict().values())
    ops = int(base_ops)+51200
    assert 4*ops<=3*6504960000
    del net
    p.mkdir(parents=True,exist_ok=False)
    start = timestamp()
    val = FrozenInput(args=args.copy(),save_dir=p)
    val(model=str(weights))
    assert len(val.frames)==144 and sum(len(x["truth"]) for x in val.frames)==331
    r = dict(name=name,dataset="neu",seed=seed,names=orig["names"],mode="span",sha256=meta[role+"_sha256"],
             arguments=args,role=role,epoch=meta["selection"] if role=="best" else 60,
             iou_thresholds=val.iouv.tolist(),frames=val.frames,native_ap=val.metrics.box.all_ap.tolist())
    assert identity(r)==identity(orig) and r["iou_thresholds"]==orig["iou_thresholds"]
    z = summarize(r)
    assert z["max_native_ap_error"]<1e-7
    if role=="best":
        # Exact agreement with archived detector metrics is required before attaching anything.
        past = read_json(RUNS/name/"validation/metrics.json")
        assert z["groups"]==past["groups"]
        for a,b in zip(orig["frames"],val.frames,strict=True):
            assert all(a[u]==b[u] for u in ("classes","scores","boxes","ious"))
    arrays = {k:np.concatenate(v) for k,v in val.obs.items()}
    assert all(len(x)==144 and np.isfinite(x).all() for x in arrays.values())
    with (p/"evidence.npz").open("xb") as f: np.savez_compressed(f,**arrays)
    dump_records(p/"predictions.json.gz",r)
    put(p/"metrics.json",z)
    receipt = dict(study=manifest,seed=seed,role=role,selection=r["epoch"],weight=r["sha256"],
                   parameters=int(params),ops=ops,started=start,finished=timestamp(),raw_nms_identical=True,
                   archived_exact=role=="best",files={n:digest(p/n) for n in
                   ("evidence.npz","predictions.json.gz","metrics.json")})
    put(p/"audit.json",receipt)
    confirm(seed,role,manifest)
    print(timestamp(),name,role,z["groups"]["slender"]["weighted_ap"],z["groups"]["all"]["macro_ap"],flush=True)
    return receipt


def main():
    assert sys.dont_write_bytecode and __debug__ and Path.cwd()==ROOT
    assert len(sys.argv)==2 and sys.argv[1] in ("capture","verify")
    lock=OUT/"study_lock.json"
    study=read_json(lock)
    assert study["source"]==paths() and study["seeds"]==list(SEEDS) and study["roles"]==list(ROLES)
    assert study["dataset"]=="neu" and study["train_only_screened"] and study["method"]
    validate_protocol()
    torch.set_num_threads(2)
    fn=capture if sys.argv[1]=="capture" else confirm
    for seed in SEEDS:
        for role in ROLES:
            print(seed,role,fn(seed,role,digest(lock))["weight"],flush=True)


if __name__=="__main__":
    main()
