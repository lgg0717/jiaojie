"""GC10-only reference and shared immutable inputs. Never substitutes the NEU spread."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
from pathlib import Path
import hashlib
import sys
import numpy as np
import yaml
from scripts.crossfit.folds import put
from scripts.status import ROOT,RUNS,digest,read_json,history
from scripts.support import source_id
from scripts.sensitivity import joint

OUT=ROOT/"reports/contour_gc"
BASE=ROOT/"data/gc10"
DATA=ROOT/"configs/gc10.yaml"
REF=OUT/"reference.json"
DOC=OUT/"跨库预设.md"
SEEDS=(42,43,44)
ROLES=("best","last")
DETECTOR=(1864494,4793292800)
REFERENCE=(2591790,6509260800)
WINDOW=(16,19,656,332)
SIZE=(1000,2048)
HW=(313,640)
SHAPE=(352,672)


def signed(paths):
    return {Path(p).relative_to(ROOT).as_posix():digest(Path(p)) for p in paths}


def split(part):
    assert part in ("train","valid")
    cfg=yaml.safe_load(DATA.read_text("utf-8-sig"))
    assert set(cfg)=={"path","train","val","nc","names"} and Path(cfg["path"]).resolve()==BASE
    assert cfg["train"]=="images/train" and cfg["val"]=="images/valid" and cfg["nc"]==10
    fs=sorted((BASE/"images"/part).glob("*.jpg"))
    assert len(fs)==dict(train=1840,valid=230)[part]
    rows=[]
    assert not any((BASE/"images"/part).glob("*.npy"))
    for p in fs:
        q=BASE/"labels"/part/(p.stem+".txt")
        assert p.resolve()==p and q.resolve()==q
        n=sum(bool(t.strip()) for t in q.read_text("utf-8-sig").splitlines())
        rows.append(f"{p.name}:{digest(p)}:{digest(q)}:{n}")
    key=hashlib.sha256("\n".join(rows).encode()).hexdigest()
    ledger=read_json(ROOT/"evidence/baseline.json")
    assert key==ledger["splits"]["gc10_"+part]["split_manifest_sha256"]
    return fs,key


def reference():
    neu=ROOT/"reports/contour/decision.json"
    assert read_json(neu)["status"]=="neu_supported" and read_json(neu)["study"]==digest(neu.parent/"study_lock.json")
    identity=signed([Path(__file__),DOC,neu,neu.parent/"study_lock.json",DATA,ROOT/"scripts/bootstrap.py",
                     ROOT/"scripts/sensitivity/joint.py",ROOT/"scripts/metrics.py",ROOT/"scripts/support.py",
                     ROOT/"configs/contour/study.yaml",ROOT/"evidence/baseline.json"])
    results={}
    for role in ROLES:
        curves=[]; records=[]
        for s in SEEDS:
            name=f"gc10_r0_s{s}"
            assert len(history(RUNS/name))==100
            a,r=joint.measure(name,role)
            assert r["sources"]==127 and r["frames"]==230 and r["shapes"]==[list(SHAPE)]
            curves.append(a);records.append(r)
        array=np.stack(curves)
        result=joint.compare(array)
        path=OUT/f"reference_{role}.npy"
        if path.exists():
            np.testing.assert_array_equal(np.load(path,allow_pickle=False),array)
        else:
            with path.open("xb") as f: np.save(f,array,allow_pickle=False)
        results[role]=dict(records=records,statistics=result,curves=digest(path))
        print(role,[(key,m["mean"],m["sd"]) for key,m in result.items()],flush=True)
    splits={part:split(part)[1] for part in ("train","valid")}
    st=results["best"]["statistics"]
    minimum=dict(slender=st["slender"]["mean"]+st["slender"]["sd"],all=st["all"]["mean"])
    put(REF,dict(inputs=identity,results=results,splits=splits,minimum=minimum,seeds=SEEDS,draws=5000))
    print(minimum,digest(REF),flush=True)


def baseline(role):
    assert role in ROLES
    ref=read_json(REF)
    assert ref["inputs"]==signed([ROOT/p for p in ref["inputs"]])
    p=OUT/f"reference_{role}.npy"
    assert digest(p)==ref["results"][role]["curves"]
    return np.load(p,allow_pickle=False)


def decision(arrays,budgets):
    stats={r:joint.compare(arrays[r],baseline(r)) for r in ROLES}
    v=stats["best"]
    criteria=dict(slender=bool(v["slender"]["value"]>=v["slender"]["baseline_sd"]),
                  all=bool(v["all"]["value"]>=0),
                  reductions=bool(len(budgets)==3 and all(min(b["reduction"])>=25 for b in budgets)),
                  positive_interval=bool(v["slender"]["joint95"][0]>0))
    state="gc10_supported" if all(criteria.values()) else (
        "gc10_uncertain" if all(criteria[k] for k in ("slender","all","reductions")) else "gc10_below_target")
    return dict(results=stats,criteria=criteria,status=state,overall_risk=bool(v["all"]["joint95"][0]<0))


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    reference()
