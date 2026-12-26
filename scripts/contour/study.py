"""Freeze a training-only screening choice and evaluate the signed detector readout."""
import argparse
from pathlib import Path
import sys
from hashlib import sha256
import yaml
import numpy as np
import cv2
from scripts.contour import source,axis_fit,budget,evaluate
from scripts.contour.source import torch,timestamp,ROOT,RUNS,SEEDS,ROLES
from scripts.crossfit import folds,screen,bank
from scripts.status import read_json,digest
from scripts.sensitivity import decision,joint
from models.contour import readout

OUT=ROOT/"reports/contour"
CFG=ROOT/"configs/contour/study.yaml"
LOCK=OUT/"study_lock.json"


def inputs():
    files=[Path(__file__),Path(evaluate.__file__),Path(axis_fit.__file__),Path(budget.__file__),
           ROOT/"scripts/contour/metrics.py",ROOT/"scripts/contour/statistics.py",ROOT/"scripts/contour/__init__.py",
           ROOT/"scripts/contour/timing.py",OUT/"train_preflight.json",
           ROOT/"scripts/metrics.py",ROOT/"scripts/mechanism.py",ROOT/"scripts/bootstrap.py",
           ROOT/"scripts/sensitivity/decision.py",ROOT/"scripts/sensitivity/joint.py",ROOT/"scripts/status.py",
           ROOT/"scripts/train.py",ROOT/"scripts/crossfit/folds.py",ROOT/"scripts/crossfit/screen.py",
           ROOT/"scripts/crossfit/fusion.py",ROOT/"scripts/crossfit/axis_screen.py",
           ROOT/"reports/protocol/R0五种子比较预设.md",ROOT/"configs/protocol/r0_five_seed.yaml",
           ROOT/"reports/protocol/r0_stats.json",ROOT/"reports/aperture/keep/decision.json",
           ROOT/"reports/aperture/local_replay.json",ROOT/"reports/bandwidth/tied/decision.json",
           OUT/"priors.json",axis_fit.LOCK,CFG,OUT/"验证预设.md",
           folds.OUT/"all_training_checked.json",folds.OUT/"screen_lock.json",folds.OUT/"transverse_diagnostic_lock.json"]
    files += [ROOT/"models/contour"/n for n in ("__init__.py","evidence.py","features.py","axis.py","tabular.py",
              "fusion.py","forest.py","transverse.py","readout.py")]
    files += [screen.OUT/(n+".json") for n in ("geometry","screen","axis_screen","fusion","transverse")]
    files += [folds.OUT/f"train{i}.json" for i in range(3)]
    for k in range(3):
        files += [screen.STORE/f"fold{k}.json"]
        for v in screen.VIEWS:
            files += [screen.CACHE/f"f{k}_{v}/features.json",screen.CACHE/f"f{k}_{v}/evidence.npz"]
    for s in SEEDS:
        for kind in bank.at.METHODS:
            files.extend([axis_fit.directory(s,kind)/n for n in ("receipt.json","last.npz")])
    auxiliary=OUT/"fitted.json"
    if auxiliary.exists():
        files.extend([auxiliary,OUT/"auxiliary_lock.json",OUT/"附加拟合预设.md",
                      ROOT/"scripts/contour/additional.py",screen.OUT/"pooled.json"])
        assert read_json(auxiliary)["plan"]==digest(OUT/"auxiliary_lock.json")
        assert all(digest(ROOT/f)==h for f,h in read_json(OUT/"auxiliary_lock.json")["sources"].items())
        for path,h in read_json(auxiliary)["files"].items():
            assert digest(ROOT/path)==h
            files.append(ROOT/path)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def config():
    c=yaml.safe_load(CFG.read_text("utf8"))
    assert c["dataset"]=="neu" and c["split"]=="val" and c["seeds"]==list(SEEDS)
    assert c["baseline_seeds"]==list(joint.FIVE) and c["roles"]==list(ROLES)
    assert c["method"]=="main" and "off" in c["arms"] and c["arms"]["off"]=={"family":"off"}
    assert not c["test_access"] and not c["cr7_access"] and c["train_only_screened"]
    assert c["selection"]=="frozen_student_all_class_best" and c["verify_last"]
    assert len(c["order"])==len(c["arms"])==len(set(c["order"])) and set(c["order"])==set(c["arms"])
    assert c["order"][:2]==["off","main"] and c["directional_controls_only_after_pass"]
    return c


def lock():
    assert not LOCK.exists() and not source.STORE.exists()
    c=config()
    for arm in c["order"]:
        for seed in SEEDS:
            assert not (RUNS/f"contour_neu_{arm}_s{seed}").exists()
    decision.validate_protocol()
    assert not read_json(ROOT/"reports/aperture/keep/decision.json")["direction_supported"]
    axis_fit.complete()
    for seed in SEEDS: source.source_spec(seed)
    for name in ("screen_lock.json","transverse_diagnostic_lock.json"):
        r=read_json(folds.OUT/name)
        assert all(digest(ROOT/f)==v for f,v in r.get("files",r.get("code")).items())
    assert read_json(bank.PLAN)["code"]==bank.sources()
    files=inputs()
    for arm in c["order"]:
        for seed in SEEDS:
            fn,cost,artifact=build(c["arms"][arm],seed)
            budget.validate(cost)
    folds.put(LOCK,dict(c,source=source.paths(),files=files,created=timestamp()))
    print(digest(LOCK),flush=True)


def verify():
    a=read_json(LOCK)
    assert a["source"]==source.paths() and a["files"]==inputs()
    assert {k:v for k,v in a.items() if k not in ("source","files","created")}==config()
    decision.validate_protocol()
    return a


def build(spec,seed):
    family=spec["family"]
    net,trees=None,None
    provenance={"spec":spec}
    if family in ("axis","fusion","adapt"):
        net,receipt=axis_fit.load(seed,spec["kind"])
        provenance["axis"]=receipt["sha256"]
    if "weights" in spec:
        w=ROOT/spec["weights"].format(seed=seed)
        assert w.resolve().is_relative_to(RUNS/"contour_fit")
        assert read_json(OUT/"fitted.json")["files"][w.relative_to(ROOT).as_posix()]==digest(w)
        provenance["trees"]=digest(w)
        trees=readout.load_trees(w)
    if family=="adapt":
        path=ROOT/spec["adapter"].format(seed=seed)
        assert path.resolve().is_relative_to(RUNS/"contour_fit")
        assert read_json(OUT/"fitted.json")["files"][path.relative_to(ROOT).as_posix()]==digest(path)
        net=readout.load_axis(path)
        provenance["adapter"]=digest(path)
    if family=="off":
        cost=dict(parameters=0,ops=0)
    else:
        cost=budget.extra(net,trees,photo=family in ("axis","fusion","adapt") or spec.get("photo",False))
    artifact=sha256(joint.serial(provenance)).hexdigest()
    return lambda x:readout.predict(x,spec,net,trees),cost,artifact


def arm(name,verify_only=False):
    a=verify()
    pos=a["order"].index(name)
    for prev in a["order"][:pos]:
        r,_=evaluate.read(OUT/prev)
        if prev=="main":assert r["direction_supported"]
    if name!="off":
        assert all((source.STORE/source.student(s)/role/"audit.json").is_file() for s in SEEDS for role in ROLES)
    if pos>=2: assert evaluate.read(OUT/"main")[0]["direction_supported"]
    fns={s:build(a["arms"][name],s) for s in SEEDS}
    records={}
    for k,(fun,c,h) in fns.items():
        records[str(k)]=dict(artifact=h,**budget.validate(c))
    costs=[max(c[key] for fn,c,h in fns.values()) for key in ("parameters","ops")]
    # Match each detector with the same-numbered fixed calibrator explicitly outside the inference function.
    def infer(obs,seed):
        return fns[seed][0](obs)
    hashes={k:h for k,(fn,c,h) in fns.items()}
    if verify_only: assert (OUT/name/"budget.json").exists()
    folds.put(OUT/name/"budget.json",records)
    result=evaluate.run(OUT/name,name,infer,*costs,hashes,verify_only)
    evaluate.read(OUT/name)
    return result


def series(verify_only=False):
    a=verify()
    done=[]
    for name in a["order"]:
        result=arm(name,verify_only)
        done.append(name)
        if name=="main" and not result["direction_supported"]:
            break
    if len(done)>2:
        controls={k:evaluate.compare(OUT/"main",OUT/k) for k in done if k!="main"}
        folds.put(OUT/"controls.json",controls)
    result=evaluate.read(OUT/"main")[0]
    record=dict(arms=done,signatures={k:digest(OUT/k/"decision.json") for k in done},study=digest(LOCK),
                status="neu_supported" if result["direction_supported"] else
                       ("uncertain_neu" if result["magnitude_pass"] else "stop_neu"))
    if verify_only: assert (OUT/"decision.json").exists()
    folds.put(OUT/"decision.json",record)
    print(record,flush=True)


if __name__=="__main__":
    assert Path.cwd()==ROOT and __debug__ and sys.dont_write_bytecode
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("lock","verify_lock","series","verify","arm","check"))
    parser.add_argument("name",nargs="?")
    opts=parser.parse_args()
    if opts.action=="lock": lock()
    elif opts.action=="verify_lock": verify()
    elif opts.action in ("arm","check"): arm(opts.name,opts.action=="check")
    else: series(opts.action=="verify")
