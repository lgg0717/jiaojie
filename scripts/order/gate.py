"""Ordered, prospective three-seed verification of ordinal supervision of competing positive detections. Only audited runs can advance."""
import argparse,json,yaml
from pathlib import Path
from statistics import mean
from scripts.phase.gate import (ROOT,RUNS,DATA,SEEDS,DEP,verify_data,endpoints,history,now,digest,read_json,METRIC,
                                   status as previous_status)

REPORT=ROOT/"reports/order"
WORK=RUNS/"order"
LOCK=REPORT/"study_lock.json"
PLAN=ROOT/"configs/order/experiment.yaml"
CONFIGS=MODES=("cross","plain","iou","intact","abrupt","base")
PASSES=tuple(f"od_{ds}_{v}_s{s}" for v in MODES for ds in DATA for s in SEEDS)
REFERENCE=("r0","fullspan")
DEP=tuple(dict.fromkeys((*DEP,"utils/loss.py","utils/tal.py","nn/modules/head.py")))
FILES=("models/order/__init__.py","models/order/objective.py","models/order/bridge.py",
       "scripts/order/gate.py","scripts/order/prepare.py","scripts/order/trial.py","scripts/order/series.py",
       "scripts/order/audit.py","scripts/order/check.py","scripts/order/verify_events.py",
       "configs/order/experiment.yaml","reports/order/研究预设.md","reports/order/排序复测预设.md","reports/order/preflight.json",
       "reports/phase/study_lock.json","reports/phase/inventory.json","reports/phase/inventory.csv","reports/phase/results.json",
       "reports/dispersion/inspection_lock.json","reports/dispersion/inspection.json","reports/dispersion/precedence_lock.json",
       "reports/dispersion/precedence.json","reports/dispersion/precedence.csv","reports/dispersion/同框排序检查.md",
       "reports/dispersion/同框排序检查预设.md","scripts/dispersion/precedence.py","scripts/dispersion/observe.py",
       "scripts/order/replay.py","scripts/visibility/predict.py","reports/viewer_audit.json",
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
    assert earlier["result"]==read_json(ROOT/"reports/phase/results.json")["outcome"] in ("stop_neu","stop_gc10")
    assert read_json(ROOT/"reports/phase/inventory.json")["totals"]["training"]==163+len(earlier["completed"])
    q=read_json(ROOT/"reports/dispersion/precedence.json")
    assert q["eligible"] and q["check"]==digest(ROOT/"reports/dispersion/precedence_lock.json")
    assert not read_json(ROOT/"reports/dispersion/inspection.json")["eligible"]
    assert all(x["gap"]>0 and x["lo"]>0 for x in q["groups"] if x["group"]=="slender")
    for k,h in read_json(ROOT/"reports/dispersion/inspection.json")["records"].items():
        assert digest(ROOT/k)==h["sha256"]
    plan=yaml.safe_load(PLAN.read_text("utf-8"))
    assert list(DATA)==plan["datasets"] and list(SEEDS)==plan["seeds"]
    assert list(MODES)==plan["order"]==list(plan["versions"])
    assert (plan["ramp_epochs"],plan["min_score"],plan["competition_iou"])==(50,.25,.70)
    for v,w in plan["versions"].items():
        assert w["parent"]==("r0" if v in ("base","intact") else "fullspan")
        assert w["ramp"]==(v not in ("intact","abrupt"))
        assert (w["loss"]=="span")==(w["parent"]=="fullspan") and (w["compression"]=="none")==(v=="intact")
        assert w["objective"]==dict(cross="short",plain="none",iou="iou",intact="none",abrupt="short",base="short")[v]
    assert not plan["test_access"] and not plan["allow_external"]
    assert (plan["source_epochs"],plan["recovery_epochs"])==(100,60)
    check=read_json(REPORT/"preflight.json")
    assert len(check["values"])==4 and all(digest(ROOT/k)==v for k,v in check["code"].items())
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
    proof=read_json(RUNS/n/"order_audit.json")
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
                n=f"od_{ds}_{v}_s{s}"
                if not (RUNS/n/"order_audit.json").exists():
                    return finish("pending",n)
                row=evidence(n)
                rows.append(row)
                done.append(row)
            m={k:mean(x["delta"][k] for x in rows) for k in ("slender","all","other")}
            means[ds+"_"+v]=m
            if v=="cross" and not (m["slender"]>0 and m["all"]>=0 and all(r["budget"] for r in rows)):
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
