"""Reproduce one predeclared postprocessing arm on the fixed development sources."""
from pathlib import Path
import sys
import argparse
import time
import numpy as np
from scripts.contour import source
from scripts.contour.metrics import metric_record,curves,decision_neu
from scripts.contour.source import STORE,SEEDS,ROLES,ROOT,RUNS,paths,source_spec,student,confirm,records,dump_records
from scripts.status import digest,read_json
from scripts.metrics import summarize,common_errors
from scripts.crossfit.folds import put
from scripts.sensitivity import joint,decision
from scripts.train import timestamp,torch


def check_source(seed,role):
    # The capture lock is immutable even when a separately locked later experiment reuses these inputs.
    study = source.OUT/"study_lock.json"
    assert read_json(study)["source"]==paths()
    audit=confirm(seed,role,digest(study))
    folder=STORE/student(seed)/role
    r=records(folder/"predictions.json.gz")
    with np.load(folder/"evidence.npz",allow_pickle=False) as f:
        obs=dict(f)
    assert len(obs["count"])==len(r["frames"])
    for i,frame in enumerate(r["frames"]):
        a=obs["native"][i,:obs["count"][i]]
        np.testing.assert_array_equal(a[:,:4],np.asarray(frame["boxes"]).reshape(-1,4))
        np.testing.assert_array_equal(a[:,4],np.asarray(frame["scores"]))
        np.testing.assert_array_equal(a[:,5],np.asarray(frame["classes"]))
    return r,obs,audit


def scope(folder):
    assert folder==folder.resolve() and folder.parent.parent==ROOT/"reports" and folder.name.isidentifier()


def run(folder,arm,fn,params,operations,artifact,verify=False):
    scope(folder)
    lock=folder.parent/"study_lock.json"
    plan=read_json(lock)
    assert plan["dataset"]=="neu" and plan["seeds"]==list(SEEDS) and plan["roles"]==list(ROLES)
    assert arm==folder.name and arm in plan["arms"] and not plan["test_access"]
    assert plan["files"][Path(__file__).relative_to(ROOT).as_posix()]==digest(Path(__file__))
    assert all(digest(ROOT/k)==v for k,v in plan["files"].items())
    assert params>=0 and operations>=0
    assert 4*(1863714+params)<=3*2591010 and 4*(4788992000+operations)<=3*6504960000
    assert set(artifact)==set(SEEDS) and all(len(v)==64 for v in artifact.values())
    all_info=[]
    series={role:[] for role in ROLES}
    budget=[]
    if verify:
        assert (folder/"decision.json").is_file()
    for seed in SEEDS:
        for role in ROLES:
            orig,obs,audit=check_source(seed,role)
            title=f"{folder.parent.name}_neu_{arm}_s{seed}"
            dest=RUNS/title/role
            if not verify:
                dest.mkdir(exist_ok=True,parents=True)
            model_id=joint.serial(dict(artifact=artifact[seed],detector=orig["sha256"],arm=arm,
                                       study=digest(lock)))
            import hashlib
            # Route this checkpoint to its predeclared weights. The model only receives
            # pixels, geometry of the letterbox and detector outputs.
            dets=fn(obs,seed)
            r,z=metric_record(orig,dets,hashlib.sha256(model_id).hexdigest(),title)
            a,missing=curves(r,z)
            if arm=="off":
                assert z["groups"]==summarize(orig)["groups"]
                assert all(x["boxes"]==y["boxes"] and x["scores"]==y["scores"]
                           for x,y in zip(r["frames"],orig["frames"],strict=True))
            series[role].append(a)
            if verify:
                assert (dest/"predictions.json.gz").is_file() and (dest/"metrics.json").is_file()
            dump_records(dest/"predictions.json.gz",r)
            put(dest/"metrics.json",z)
            item=dict(student=student(seed),arm=arm,seed=seed,role=role,epoch=audit["selection"],
                      detector=audit["weight"],deployment=r["sha256"],input_audit=digest(STORE/student(seed)/role/"audit.json"),
                      parameters=audit["parameters"]+params,ops=audit["ops"]+operations,
                      missing=missing,slender=a[0,0],all=a[0,1],matched=common_errors(orig,r),
                      native_ap_error=z["max_native_ap_error"],
                      files={p:digest(dest/p) for p in ("predictions.json.gz","metrics.json")})
            all_info.append(item)
            if role=="best":
                budget.append(dict(parameters=item["parameters"],ops=item["ops"]))
            print(arm,seed,role,a[0].round(5).tolist(),flush=True)
    series={role:np.stack(items) for role,items in series.items()}
    hash_curves={}
    for role,a in series.items():
        p=folder/f"{role}.npy"
        if verify or p.exists():
            np.testing.assert_array_equal(a,np.load(p,allow_pickle=False))
        else:
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open("xb") as f: np.save(f,a,allow_pickle=False)
        hash_curves[role]=digest(p)
    summary=decision_neu(series,budget)
    result=dict(summary,arm=arm,seeds=list(SEEDS),roles=list(ROLES),records=all_info,
                artifact={str(k):h for k,h in artifact.items()},study=digest(lock),reference=digest(decision.REF),curves=hash_curves,
                cost_extra=dict(parameters=params,ops=operations),dataset="neu",split="val",replicates=5000)
    put(folder/"decision.json",result)
    print(arm,decision.fmt(result),flush=True)
    return result


def read(folder):
    scope(folder)
    r=read_json(folder/"decision.json")
    assert r["study"]==digest(folder.parent/"study_lock.json")
    assert r["reference"]==digest(decision.REF) and r["dataset"]=="neu"
    assert r["seeds"]==list(SEEDS) and r["roles"]==list(ROLES)
    assert [x["seed"] for x in r["records"]]==[s for s in SEEDS for _ in ROLES]
    arrays={}
    for role in ROLES:
        p=folder/f"{role}.npy"
        assert digest(p)==r["curves"][role]
        arrays[role]=np.load(p,allow_pickle=False)
        assert arrays[role].shape==(3,5001,2)
    for obs in r["records"]:
        dest=folder_for(folder,obs)
        assert all(digest(dest/f)==h for f,h in obs["files"].items())
    z=decision_neu(arrays,[x for x in r["records"] if x["role"]=="best"])
    assert all(joint.serial(val)==joint.serial(r[k]) for k,val in z.items())
    return r,arrays


def folder_for(folder,obs):
    return RUNS/f"{folder.parent.name}_neu_{folder.name}_s{obs['seed']}"/obs["role"]


def compare(a,b):
    _,which=read(a)
    _,control=read(b)
    return {role:joint.compare(which[role],control[role]) for role in ROLES}
