"""Ordered, conditional-overlap training with the same signed seed, cost and accuracy criteria."""
import argparse,json,yaml
from pathlib import Path
from statistics import mean
from scripts.order.gate import (ROOT,RUNS,DATA,SEEDS,DEP,verify_data,endpoints,history,now,digest,read_json,METRIC,
                                   status as previous_status)

REPORT=ROOT/"reports/interval"
WORK=RUNS/"interval"
LOCK=REPORT/"study_lock.json"
PLAN=ROOT/"configs/interval/experiment.yaml"
CONFIGS=MODES=("joint","plain","along","ordinary","basic","intact")
PASSES=tuple(f"iv_{ds}_{v}_s{s}" for v in MODES for ds in DATA for s in SEEDS)
REFERENCE=("r0","fullspan")
DEP=tuple(dict.fromkeys((*DEP,"utils/loss.py","utils/tal.py","nn/modules/head.py")))
FILES=("models/interval/__init__.py","models/interval/geometry.py","models/interval/loss.py",
       "scripts/interval/gate.py","scripts/interval/prepare.py","scripts/interval/trial.py","scripts/interval/series.py",
       "scripts/interval/audit.py","scripts/interval/check.py","scripts/interval/verify_events.py",
       "scripts/interval/actual.py","reports/interval/实批梯度预设.md",
       "scripts/interval/seal.py","scripts/interval/diagnose.py","scripts/interval/crosscheck_signal.py",
       "configs/interval/experiment.yaml","reports/interval/研究预设.md","reports/interval/preflight.json",
       "reports/interval/signal_lock.json","reports/interval/signal.json","reports/interval/assignment.csv",
       "reports/interval/chain.csv","reports/interval/chain_targets.csv","reports/interval/梯度方向.md",
       "reports/interval/梯度检查预设.md","reports/interval/几何推导与近邻.md","reports/interval/confirmation.json",
       "reports/order/study_lock.json","reports/order/inventory.json","reports/order/inventory.csv","reports/order/results.json",
       "reports/order/precision_lock.json","scripts/order/gate.py","scripts/dispersion/observe.py",
       "scripts/phase/gate.py","scripts/stripe/gate.py","scripts/peer/gate.py","scripts/peer/prepare.py",
       "models/peer/network.py","models/section/filters.py","models/subspace/operators.py",
       "scripts/section/sampling.py","scripts/subspace/gate.py","scripts/retention/gate.py","scripts/subspace/diagnose.py",
       "scripts/visibility/gate.py","scripts/visibility/statistics.py","scripts/train.py","scripts/status.py",
       "scripts/evaluate.py","scripts/metrics.py","scripts/bootstrap.py","scripts/gray_cache.py","scripts/pack_gc10.py",
       "scripts/trace_train.py","scripts/guided_train.py","scripts/guard_mass.py","scripts/series.py",
       "scripts/audit_checkpoints.py","models/regression.py","models/steel.py","configs/transfer.yaml","configs/steel.yaml",
       "configs/neu.yaml","configs/gc10.yaml","scripts/edge_init.py","scripts/subspace/sample.py",
       "docs/研究目标_20261217.md","evidence/baseline.json","runs/cache/gc10_train_640.json")+tuple(
       f"runs/section/pilot/{ds}/{f}" for ds in DATA for f in ("record.json","fit.npz"))+tuple(
       f"runs/dispersion/inspection/{ds}_fullspan_s{s}.npz" for ds in DATA for s in SEEDS)


def identity(n):
    assert n in PASSES
    _,ds,v,s=n.split("_")
    return ds,v,int(s[1:])


def arm(n):
    ds,v,s=identity(n)
    return read_json(LOCK)["spec"]["versions"][v]


def reference(ds,v,s):
    assert ds in DATA and v in REFERENCE and s in SEEDS
    return f"{ds}_{v}_s{s}"


def bank(n):
    identity(n)
    return WORK/"initial"/n


def library():
    loc=ROOT/".venv/Lib/site-packages/ultralytics"
    return {name:digest(loc/name) for name in DEP}


def freeze():
    assert not LOCK.exists() and not any((RUNS/n).exists() or bank(n).exists() for n in PASSES)
    earlier=previous_status()
    assert earlier["result"]==read_json(ROOT/"reports/order/results.json")["outcome"] in ("stop_neu","stop_gc10")
    assert read_json(ROOT/"reports/order/inventory.json")["totals"]["training"]==166+len(earlier["completed"])
    from scripts.interval.seal import inspect,LOCK as PRIOR
    inspect()
    q=read_json(REPORT/"signal.json")
    assert q["eligible"] and q["protocol"]==digest(PRIOR)
    assert all(r["less_wrong"]>0 and r["change_both"]>0 for r in q["values"].values())
    assert read_json(REPORT/"confirmation.json")["protocol"]==digest(PRIOR)
    plan=yaml.safe_load(PLAN.read_text("utf-8"))
    assert list(DATA)==plan["datasets"] and list(SEEDS)==plan["seeds"]
    assert list(MODES)==plan["order"]==list(plan["versions"])
    assert plan["minimum_aspect"]==4
    for v,w in plan["versions"].items():
        assert w["parent"]==("r0" if v in ("ordinary","basic","intact") else "fullspan")
        assert (w["loss"]=="span")==(w["parent"]=="fullspan") and (w["compression"]=="none")==(v=="intact")
        assert w["objective"]==dict(joint="short",plain="none",along="along",ordinary="short",basic="none",intact="none")[v]
    assert not plan["test_access"] and not plan["allow_external"]
    assert (plan["source_epochs"],plan["recovery_epochs"])==(100,60)
    check=read_json(REPORT/"preflight.json")
    assert len(check["values"])==6 and all(digest(ROOT/k)==v for k,v in check["code"].items())
    configs=yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf-8-sig"))
    parents={}
    for ds in DATA:
        verify_data(ds)
        for s in SEEDS:
            for v in REFERENCE:
                name=reference(ds,v,s)
                p=RUNS/name
                r=read_json(p/"record.json")
                assert r["status"]=="completed" and r["epochs"]==100
                assert r["spec"]["recipe"]==configs and r["spec"]["loss"]==("base" if v=="r0" else "span")
                assert r["spec"]["dataset"]==ds and r["spec"]["seed"]==s
                assert r["best_sha256"]==digest(p/"weights/best.pt")==read_json(p/"validation/metrics.json")["sha256"]
                assert r["last_sha256"]==digest(p/"weights/last.pt")
                parents[name]={f:digest(p/f) for f in ["record.json","results.csv","transfer.json","validation/metrics.json",
                                       "validation/predictions.json.gz","weights/best.pt","weights/last.pt"]}
    assert len(FILES)==len(set(FILES))
    proof=dict(time=now(),files={k:digest(ROOT/k) for k in FILES},library=library(),spec=plan,
               references=parents,order=PASSES,testing=False)
    with LOCK.open("x",encoding="utf-8") as out:
        json.dump(proof,out,indent=2,allow_nan=False,ensure_ascii=False)
    print(proof["time"],digest(LOCK),"frozen",flush=True)


def verify_lock(live=True):
    st=read_json(LOCK)
    assert not st["testing"] and st["order"]==list(PASSES)
    assert st["spec"]==yaml.safe_load(PLAN.read_text("utf-8")) and set(st["files"])==set(FILES)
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
    proof=read_json(RUNS/n/"interval_audit.json")
    assert proof["lock"]==digest(LOCK) and proof["name"]==n and proof["epochs"]==60
    for f,h in proof["files"].items():
        assert digest(ROOT/f)==h,f
    scores=endpoints(n)
    ref=endpoints(reference(ds,"r0",s))
    return dict(name=n,dataset=ds,seed=s,variant=v,scores=scores,delta={k:100*(scores[k]-ref[k]) for k in scores},
                budget=proof["budget"])


def status(live=True):
    verify_lock(live=live)
    done,means=[],{}
    def finish(result,next_run=None):
        forbidden=set(PASSES)-{r["name"] for r in done}
        if next_run:
            forbidden.remove(next_run)
        assert not any((RUNS/n).exists() or bank(n).exists() for n in forbidden)
        return dict(result=result,next_run=next_run,completed=done,means=means)
    for v in CONFIGS:
        for ds in DATA:
            rows=[]
            for s in SEEDS:
                n=f"iv_{ds}_{v}_s{s}"
                if not (RUNS/n/"interval_audit.json").exists():
                    return finish("pending",n)
                row=evidence(n)
                rows.append(row)
                done.append(row)
            m={k:mean(x["delta"][k] for x in rows) for k in ("slender","all","other")}
            means[ds+"_"+v]=m
            if v=="joint" and not (m["slender"]>0 and m["all"]>=0 and all(r["budget"] for r in rows)):
                return finish("stop_"+ds)
    return finish("complete")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("status","lock"))
    if p.parse_args().command=="lock":
        freeze()
    else:
        st=status()
        print(len(st["completed"]),st["means"],st["result"],st["next_run"])
