"""Development-only external comparisons with the existing benchmark recipe."""
from scripts.steel_v3.revision import base as B
from pathlib import Path
import os, json, hashlib, yaml

C, ROOT = B.C, B.ROOT
OUT = ROOT/"reports/steel_v3/horizontal"
WORK = ROOT/"runs/steel_v3/horizontal"
SRC = WORK/"sources"
FORK = SRC/"LightSDD"
LOCK = OUT/"protocol.json"
PLAN = OUT/"横向对照预设.md"
METHODS = ("v8","v26","light")
DATASETS = ("neu","gc10")
COUNTS = dict(neu=(1296,144),gc10=(1840,230))
JOBS = [(d,m,s) for d in DATASETS for s in C.SEEDS for m in METHODS]
START = dict(v8=SRC/"yolov8n.pt",v26=SRC/"yolo26n.pt",light=ROOT/"weights/yolo11n.pt")
CFG = dict(v8="yolov8n.yaml",v26="yolo26n.yaml",light="yolo11n.yaml")
ENGINE = ROOT/".venv/Lib/site-packages/ultralytics"
REV = "5ef6597bf700062d17bd5aef511ee2224608ac2b"
os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",PYTHONIOENCODING="utf-8",
                  YOLO_VERBOSE="false",WANDB_DISABLED="true",COMET_MODE="DISABLED")


def key(d,m,s):
    assert (d,m,s) in JOBS
    return f"{d}_{m}_s{s}"


def splits(ds):
    assert ds in DATASETS
    cfg=yaml.safe_load((ROOT/f"configs/{ds}.yaml").read_text("utf-8-sig"))
    val="val" if ds=="neu" else "valid"
    root=ROOT/"data"/ds
    assert Path(cfg["path"]).resolve()==root and cfg["train"]=="images/train" and cfg["val"]=="images/"+val
    assert not {"test","download"} & cfg.keys()
    names=cfg["names"]
    assert (names if isinstance(names,list) else [names[i] for i in range(len(names))])==C.NAMES[ds]
    result={}
    for part,num in zip(("train",val),COUNTS[ds]):
        lines=[]
        for f in sorted((root/"images"/part).glob("*.jpg")):
            a=root/"labels"/part/(f.stem+".txt")
            assert f.resolve()==f and a.resolve()==a
            n=sum(bool(x.strip()) for x in a.read_text("utf8").splitlines())
            lines.append(f"{f.name}:{C.sha(f)}:{C.sha(a)}:{n}")
        sig=hashlib.sha256("\n".join(lines).encode()).hexdigest()
        assert len(lines)==num and sig==C.load(ROOT/"evidence/baseline.json")["splits"][ds+"_"+part]["split_manifest_sha256"]
        result[part]=[num,sig]
    return result


def check():
    C.guard()
    lock=C.load(LOCK)
    C.check(lock["files"])
    assert lock["jobs"]==[list(j) for j in JOBS] and lock["author_commit"]==REV
    assert C.load(B.HIST/"neu/formal.json")["advance_gc10"]
    return lock


def done(d,m,s):
    return WORK/"completed"/(key(d,m,s)+".json")


def finished(d,m,s):
    path=done(d,m,s)
    rec=C.load(path)
    assert rec["job"]==[d,m,s] and rec["epochs"]==100 and rec["protocol"]==C.sha(LOCK)
    C.check(rec["files"])
    return ROOT/rec["run"]


def register():
    import subprocess
    B.check()
    assert not LOCK.exists()
    assert subprocess.check_output(["git","-C",str(FORK),"rev-parse","HEAD"],text=True).strip()==REV
    assert not subprocess.check_output(["git","-C",str(FORK),"status","--porcelain","-uno"])
    assert C.sha(START["light"])==C.load(ROOT/"evidence/baseline.json")["weights"]["weights/yolo11n.pt"]
    assert C.sha(START["v8"])=="f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
    assert C.sha(START["v26"])=="9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
    paths=[Path(__file__),PLAN,*START.values(),ROOT/"models/steel_v3/external_light.py",
           *[Path(__file__).with_name(p+".py") for p in ("run","queue")],
           *[ROOT/p for p in ("configs/steel.yaml","configs/neu.yaml","configs/gc10.yaml","models/steel.py","scripts/train.py",
              "scripts/gray_cache.py","scripts/metrics.py","scripts/bootstrap.py","scripts/sensitivity/joint.py",
              "reports/steel_v3/revision/split_check.json","reports/steel_v3/gain/neu/formal.json",
              "reports/steel_v3/gain/gc10/formal.json","reports/steel_v3/coil/final_check.json","evidence/baseline.json")],
           *[FORK/p for p in ("train.py","ultralytics/cfg/models/yolo11-LSCD+PKI.yaml","ultralytics/nn/tasks.py",
              "ultralytics/nn/modules/block.py","ultralytics/nn/extra_modules/block.py","ultralytics/nn/extra_modules/head.py")],
           *[ENGINE/p for p in ("cfg/models/v8/yolov8.yaml","cfg/models/26/yolo26.yaml","cfg/models/11/yolo11.yaml",
             "nn/tasks.py","nn/modules/head.py","engine/trainer.py","utils/loss.py","utils/nms.py","data/augment.py")]]
    C.lock(LOCK,paths,jobs=JOBS,author_commit=REV,ultralytics="8.4.192",
           source_url="https://github.com/ultralytics/assets/releases/download/v8.4.0/",
           previous_results_known=True,split_checks={d:splits(d) for d in DATASETS},
           packed_gc10=(ROOT/"runs/cache/gc10_train_640.json").exists() and (ROOT/"reports/gc10_cache_checks.json").exists())
    check()


if __name__=="__main__":
    register()
