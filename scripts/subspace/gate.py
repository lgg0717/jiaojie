"""One prospectively locked weight-compression study, independently gated from prior methods."""
import argparse
import json
from pathlib import Path
from statistics import mean

import yaml
from scripts.status import ROOT,RUNS,read_json,digest,history,METRIC
from scripts.visibility.gate import DEP,DATA,SEEDS,now,endpoints,verify_data

REPORT=ROOT/"reports/subspace"
LOCK=REPORT/"study_lock.json"
PLAN=ROOT/"configs/subspace/experiment.yaml"
CONFIGS=("sides","iso","plane","ordinary","uncompressed")
PASSES=tuple(f"kr_{ds}_{v}_s{s}" for v in CONFIGS for ds in DATA for s in SEEDS)
REFERENCE=("r0","fullspan","dspan")
FILES=[
    "scripts/subspace/__init__.py","scripts/subspace/gate.py","scripts/subspace/sample.py",
    "scripts/subspace/diagnose.py","scripts/subspace/preflight.py","scripts/subspace/prepare.py",
    "scripts/subspace/trial.py","scripts/subspace/series.py","scripts/subspace/audit.py",
    "models/subspace/__init__.py","models/subspace/operators.py","models/subspace/rebuild.py",
    "scripts/train.py","scripts/status.py","scripts/evaluate.py","scripts/metrics.py","scripts/bootstrap.py",
    "scripts/edge_init.py","scripts/support.py","scripts/gray_cache.py","scripts/pack_gc10.py",
    "scripts/trace_train.py","scripts/guided_train.py","scripts/guard_mass.py","scripts/series.py",
    "scripts/visibility/gate.py","scripts/audit_checkpoints.py","models/regression.py","models/steel.py",
    "configs/steel.yaml","configs/transfer.yaml","configs/subspace/experiment.yaml","configs/neu.yaml","configs/gc10.yaml",
    "reports/subspace/研究预设.md","reports/subspace/训练图诊断.md","reports/subspace/近邻复核.md",
    "reports/subspace/neu_diagnostic.json","reports/subspace/gc10_diagnostic.json","reports/subspace/preflight.json",
    "docs/研究目标_20261217.md","reports/visibility/study_lock.json","reports/visibility/results.json",
    "reports/study_inventory.json","reports/repair_audit.json","reports/projection_audit.json",
    "reports/gc10_cache_checks.json","evidence/baseline.json","runs/cache/gc10_train_640.json"
]


def identity(n):
    assert n in PASSES
    _,ds,v,s=n.split("_")
    return ds,v,int(s[1:])


def reference(ds,m,seed):
    assert m in REFERENCE and ds in DATA and seed in SEEDS
    return f"{ds}_{m}_s{seed}"


def bank(n):
    identity(n)
    return RUNS/"subspace/initial"/n


def rank_table(ds):
    return {r["name"]:r["rank"] for r in read_json(REPORT/f"{ds}_diagnostic.json")["layers"]}


def freeze():
    assert not LOCK.exists() and not any((RUNS/n).exists() or bank(n).exists() for n in PASSES)
    from scripts.visibility.gate import status as crop_status
    prev=crop_status()
    old=read_json(ROOT/"reports/visibility/results.json")
    assert prev["result"]==old["outcome"] and prev["result"] in ("stop_neu","stop_gc10")
    assert old["totals"]["training"]==len(prev["completed"])
    assert read_json(ROOT/"reports/projection_audit.json")["outcome"]=="stop_neu"
    assert read_json(ROOT/"reports/repair_audit.json")["outcome"]=="stopped_after_neu_three_seeds"
    plan=yaml.safe_load(PLAN.read_text("utf-8"))
    assert plan["order"]==list(CONFIGS) and plan["datasets"]==list(DATA) and plan["seeds"]==list(SEEDS)
    assert not plan["test_authorized"] and not plan["external_authorized"]
    assert plan["parent_epochs"]==100 and plan["recovery_epochs"]==60
    cfg=yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf-8-sig"))
    preflight=read_json(REPORT/"preflight.json")
    assert preflight["script"]==digest(ROOT/"scripts/subspace/preflight.py")
    params={}
    refs={}
    for ds in DATA:
        verify_data(ds)
        obs=read_json(REPORT/f"{ds}_diagnostic.json")
        assert digest(ROOT/obs["input"])==obs["weight"]
        for k,h in obs["files"].items():
            assert digest(ROOT/k)==h
        assert len(obs["fit_names"])==192 and len(obs["check_names"])==64
        assert len(rank_table(ds))==27 and set(obs["fit_names"]).isdisjoint(obs["check_names"])
        assert obs["structure"]["saved_params"]>=.25 and obs["structure"]["saved_flops"]>=.25
        graph=preflight["datasets"][ds]["graph"]
        assert graph["parameters"]==obs["structure"]["params"] and graph["gflops"]==obs["structure"]["gflops"]
        params[ds]=dict(ranks=rank_table(ds),graph=graph)
        for seed in SEEDS:
            for v in REFERENCE:
                n=reference(ds,v,seed)
                folder=RUNS/n
                record=read_json(folder/"record.json")
                spec=record["spec"]
                assert record["status"]=="completed" and record["epochs"]==100
                assert (spec["dataset"],spec["seed"],spec["recipe"])==(ds,seed,cfg)
                assert spec["loss"]==("base" if v=="r0" else "span")
                assert record["best_sha256"]==digest(folder/"weights/best.pt")
                assert record["last_sha256"]==digest(folder/"weights/last.pt")
                assert read_json(folder/"validation/metrics.json")["sha256"]==record["best_sha256"]
                refs[n]={p:digest(folder/p) for p in ["record.json","transfer.json","results.csv","validation/metrics.json","validation/predictions.json.gz"]}
    library=ROOT/".venv/Lib/site-packages/ultralytics"
    proof=dict(time=now(),files={p:digest(ROOT/p) for p in FILES},plan=PASSES,spec=plan,
               references=refs,library={p:digest(library/p) for p in DEP},shapes=params,
               previous_data_study=prev["result"],test_authorized=False)
    with LOCK.open("x",encoding="utf-8") as out:
        json.dump(proof,out,indent=2,ensure_ascii=False,allow_nan=False)
    print(proof["time"],"locked kernel compression",digest(LOCK),flush=True)


def verify_lock(live=True):
    proof=read_json(LOCK)
    assert proof["plan"]==list(PASSES) and set(proof["files"])==set(FILES)
    assert not proof["test_authorized"] and proof["previous_data_study"] in ("stop_neu","stop_gc10")
    for p,h in proof["files"].items():
        assert digest(ROOT/p)==h,p
    assert yaml.safe_load(PLAN.read_text("utf-8"))==proof["spec"]
    if live:
        library=ROOT/".venv/Lib/site-packages/ultralytics"
        for p,h in proof["library"].items():
            assert digest(library/p)==h,p
    for n,files in proof["references"].items():
        for p,h in files.items():
            assert digest(RUNS/n/p)==h,(n,p)
        if live and "_dspan_" not in n:
            assert digest(RUNS/n/"weights/last.pt")==read_json(RUNS/n/"record.json")["last_sha256"]
    return proof


def evidence(n):
    ds,v,s=identity(n)
    proof=read_json(RUNS/n/"operator_audit.json")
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
                n=f"kr_{ds}_{v}_s{s}"
                if not (RUNS/n/"operator_audit.json").exists():
                    return finish("pending",n)
                row=evidence(n)
                rows.append(row)
                done.append(row)
            m={k:mean(x["delta"][k] for x in rows) for k in ("slender","all","other")}
            means[ds+"_"+v]=m
            if v=="sides" and not (m["slender"]>0 and m["all"]>=0 and all(r["budget"] for r in rows)):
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
