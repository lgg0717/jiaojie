"""Ordered, prospective three-seed verification of real channel removal. Only audited runs can advance."""
import argparse,json,yaml
from pathlib import Path
from statistics import mean
from scripts.subspace.gate import (ROOT,RUNS,DATA,SEEDS,DEP,verify_data,endpoints,history,now,digest,read_json,METRIC,
                                   status as low_rank_status)

REPORT=ROOT/"reports/retention"
WORK=RUNS/"retention"
LOCK=REPORT/"study_lock.json"
PLAN=ROOT/"configs/retention/experiment.yaml"
MODES=("profile","allboxes","immediate","vanilla","intact")
PASSES=tuple(f"rs_{ds}_{v}_s{s}" for v in MODES for ds in DATA for s in SEEDS)
REFERENCE=("r0","fullspan")
DEP=(*DEP,"engine/validator.py","utils/torch_utils.py","nn/modules/block.py","nn/tasks.py")
FILES=("models/retention/__init__.py","models/retention/circuit.py","models/retention/selection.py",
       "scripts/retention/__init__.py","scripts/retention/gate.py","scripts/retention/network.py",
       "scripts/retention/observe.py","scripts/retention/joint.py","scripts/retention/scale.py","scripts/retention/check.py",
       "scripts/retention/trial.py","scripts/retention/audit.py","scripts/retention/series.py","scripts/retention/prepare.py",
       "configs/retention/experiment.yaml","reports/retention/研究预设.md","reports/retention/机制依据.md",
       "reports/retention/通道移除诊断.md","reports/retention/joint.csv","reports/retention/groups.csv",
       "reports/retention/joint_targets.csv","reports/retention/bn_response.csv","reports/retention/preflight.json",
       "scripts/subspace/gate.py","scripts/subspace/diagnose.py","scripts/subspace/sample.py",
       "reports/subspace/results.json","reports/subspace/inventory.json","reports/subspace/inventory.csv",
       "reports/subspace/study_lock.json","reports/visibility/results.json","scripts/visibility/gate.py",
       "scripts/visibility/statistics.py","scripts/train.py","scripts/status.py","scripts/evaluate.py",
       "scripts/metrics.py","scripts/bootstrap.py","scripts/edge_init.py","scripts/support.py","scripts/gray_cache.py",
       "scripts/pack_gc10.py","scripts/trace_train.py","scripts/guided_train.py","scripts/guard_mass.py",
       "scripts/series.py","scripts/audit_checkpoints.py","models/regression.py","models/steel.py",
       "configs/steel.yaml","configs/transfer.yaml","configs/neu.yaml","configs/gc10.yaml",
       "docs/研究目标_20261217.md","evidence/baseline.json","runs/cache/gc10_train_640.json")+tuple(
       f"runs/retention/{k}" for ds in DATA for k in (f"probes/{ds}_fullspan_s42/summary.json",
       f"probes/{ds}_fullspan_s42/confidence.npz",f"joint/{ds}/summary.json",f"joint/{ds}/joint.npz"))


def identity(n):
    assert n in PASSES
    _,ds,v,s=n.split("_")
    return ds,v,int(s[1:])


def arm(n):
    ds,v,s=identity(n)
    return read_json(LOCK)["plan"]["versions"][v]


def ref(ds,v,s):
    assert ds in DATA and v in REFERENCE and s in SEEDS
    return f"{ds}_{v}_s{s}"


def plan_path(n):
    identity(n)
    return WORK/"decisions"/(n+".json")


def library():
    loc=ROOT/".venv/Lib/site-packages/ultralytics"
    return {name:digest(loc/name) for name in DEP}


def freeze():
    assert not LOCK.exists() and not any((RUNS/n).exists() or plan_path(n).exists() for n in PASSES)
    assert low_rank_status()["result"]==read_json(ROOT/"reports/subspace/results.json")["outcome"]=="stop_neu"
    assert read_json(ROOT/"reports/visibility/results.json")["outcome"]=="stop_neu"
    assert read_json(ROOT/"reports/subspace/inventory.json")["totals"]["training"]==154
    plan=yaml.safe_load(PLAN.read_text("utf-8"))
    assert list(DATA)==plan["datasets"] and list(SEEDS)==plan["seeds"]
    assert list(MODES)==plan["order"]==list(plan["versions"])
    assert not plan["test_access"] and not plan["allow_external"]
    assert (plan["source_epochs"],plan["recovery_epochs"],plan["first_zero_epoch"])==(100,60,30)
    check=read_json(REPORT/"preflight.json")
    assert len(check["values"])==4 and all(digest(ROOT/k)==v for k,v in check["code"].items())
    configs=yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf-8-sig"))
    parents={}
    for ds in DATA:
        verify_data(ds)
        joint=read_json(WORK/"joint"/ds/"summary.json")
        assert all(digest(ROOT/k)==v for k,v in joint["code"].items())
        for s in SEEDS:
            for v in REFERENCE:
                name=ref(ds,v,s)
                p=RUNS/name
                r=read_json(p/"record.json")
                assert r["status"]=="completed" and r["epochs"]==100
                assert r["spec"]["recipe"]==configs and r["spec"]["loss"]==("base" if v=="r0" else "span")
                assert r["spec"]["dataset"]==ds and r["spec"]["seed"]==s
                assert r["best_sha256"]==digest(p/"weights/best.pt")==read_json(p/"validation/metrics.json")["sha256"]
                assert r["last_sha256"]==digest(p/"weights/last.pt")
                parents[name]={f:digest(p/f) for f in ["record.json","results.csv","transfer.json","validation/metrics.json",
                                       "validation/predictions.json.gz","weights/last.pt"]}
    assert len(FILES)==len(set(FILES))
    proof=dict(time=now(),files={k:digest(ROOT/k) for k in FILES},library=library(),plan=plan,
               references=parents,order=PASSES,testing=False)
    with LOCK.open("x",encoding="utf-8") as out:
        json.dump(proof,out,indent=2,allow_nan=False,ensure_ascii=False)
    print(proof["time"],digest(LOCK),"frozen",flush=True)


def verify_lock(live=True):
    st=read_json(LOCK)
    assert not st["testing"] and st["order"]==list(PASSES)
    assert st["plan"]==yaml.safe_load(PLAN.read_text("utf-8")) and set(st["files"])==set(FILES)
    for file,checksum in st["files"].items():
        assert digest(ROOT/file)==checksum,file
    if live:
        assert library()==st["library"]
    for n,c in st["references"].items():
        for file,checksum in c.items():
            assert digest(RUNS/n/file)==checksum,(n,file)
    return st


def evidence(n):
    ds,v,s=identity(n)
    p=RUNS/n
    a=read_json(p/"retention_audit.json")
    assert a["name"]==n and a["epochs"]==60 and a["lock"]==digest(LOCK)
    assert a["budget"]==(v!="intact")
    for k,h in a["files"].items():
        assert digest(ROOT/k)==h,k
    orig=endpoints(ref(ds,"r0",s))
    output=endpoints(n)
    return dict(name=n,dataset=ds,variant=v,seed=s,budget=a["budget"],scores=output,
                delta={k:100*(output[k]-orig[k]) for k in output})


def status(live=True):
    verify_lock(live)
    observed=[]
    stats={}
    def result(outcome,next_run=None):
        forbidden=set(PASSES)-{x["name"] for x in observed}-{next_run}
        assert not any((RUNS/x).exists() or plan_path(x).exists() for x in forbidden)
        return dict(result=outcome,next_run=next_run,completed=observed,means=stats)
    for v in MODES:
        for ds in DATA:
            done=[]
            for s in SEEDS:
                n=f"rs_{ds}_{v}_s{s}"
                if not (RUNS/n/"retention_audit.json").is_file():
                    return result("pending",n)
                record=evidence(n)
                done.append(record)
                observed.append(record)
            d={k:mean(r["delta"][k] for r in done) for k in ("slender","all","other")}
            stats[ds+"_"+v]=d
            if v=="profile" and not (d["slender"]>0 and d["all"]>=0 and all(r["budget"] for r in done)):
                return result("stop_"+ds)
    return result("complete")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["lock","status"])
    if parser.parse_args().command=="lock":
        freeze()
    else:
        st=status()
        print(len(st["completed"]),st["means"],st["result"],st["next_run"])
