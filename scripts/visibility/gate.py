"""Keep the training-data experiment separate from the detector and weight-transfer studies."""
import argparse
from datetime import datetime
from pathlib import Path
from statistics import mean
import json
import hashlib
import yaml
from scripts.status import ROOT, REPORT as REPORTS, RUNS, read_json, digest, history, METRIC

REPORT=REPORTS/"visibility"
LOCK=REPORT/"study_lock.json"
PLAN=ROOT/"configs/visibility/experiment.yaml"
DATA=("neu","gc10")
SEEDS=(42,43,44)
VARIANTS=("axis","core","noexpand","full")
FILES=[
    "scripts/visibility/__init__.py","scripts/visibility/crop.py","scripts/visibility/observe.py",
    "scripts/visibility/check.py","scripts/visibility/gate.py","scripts/visibility/trial.py",
    "scripts/visibility/series.py","scripts/visibility/audit.py","configs/visibility/experiment.yaml",
    "scripts/train.py","scripts/evaluate.py","scripts/metrics.py","scripts/bootstrap.py","scripts/trace_train.py",
    "scripts/audit_checkpoints.py","scripts/gray_cache.py","scripts/pack_gc10.py","scripts/series.py",
    "scripts/status.py","scripts/support.py","scripts/guard_mass.py",
    "models/steel.py","models/direct.py","models/regression.py","models/grid.py","configs/steel.yaml",
    "configs/neu.yaml","configs/gc10.yaml","reports/visibility/研究预设.md","reports/visibility/训练图复核.md",
    "reports/visibility/native_clipping.json","reports/visibility/preflight.json",
    "reports/visibility/neu_paired_crops.csv","reports/visibility/gc10_paired_crops.csv",
    "reports/repair_lock.json","reports/repair_audit.json","reports/projection_lock.json","reports/projection_audit.json",
    "reports/confirmation_lock.json","reports/gc10_cache_checks.json","reports/study_inventory.json",
    "reports/criteria.csv","docs/研究目标_20261217.md","evidence/baseline.json","runs/cache/gc10_train_640.json"
]
PASSES=tuple(f"vc_{ds}_{v}_s{s}" for v in VARIANTS for ds in DATA for s in SEEDS)
DEP=("data/augment.py","data/base.py","data/dataset.py","data/utils.py","engine/trainer.py","utils/tal.py","utils/loss.py")


def identity(n):
    assert n in PASSES
    _,ds,v,s=n.split("_")
    return ds,v,int(s[1:])


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def verify_data(ds):
    ledger=read_json(ROOT/"evidence/baseline.json")["splits"]
    for split in ("train","val" if ds=="neu" else "valid"):
        root=ROOT/"data"/ds
        entries=[]
        for f in sorted((root/"images"/split).glob("*.jpg"),key=lambda p:p.name):
            txt=root/"labels"/split/(f.stem+".txt")
            nr=sum(bool(x.strip()) for x in txt.read_text("utf-8-sig").splitlines()) if txt.exists() else 0
            entries.append(f"{f.name}:{digest(f)}:{digest(txt) if txt.exists() else 'MISSING'}:{nr}")
        assert len(entries)==dict(neu_train=1296,neu_val=144,gc10_train=1840,gc10_valid=230)[ds+"_"+split]
        assert hashlib.sha256("\n".join(entries).encode()).hexdigest()==ledger[ds+"_"+split]["split_manifest_sha256"]
        print(now(),"validated development data",ds,split,len(entries),flush=True)


def freeze():
    assert not LOCK.exists() and not any((RUNS/n).exists() for n in PASSES)
    assert read_json(REPORTS/"projection_audit.json")["outcome"]=="stop_neu"
    assert read_json(REPORTS/"repair_audit.json")["outcome"]=="stopped_after_neu_three_seeds"
    assert read_json(REPORTS/"study_inventory.json")["totals"]["training"]==148
    cfg=yaml.safe_load(PLAN.read_text("utf-8"))
    assert cfg["seeds"]==list(SEEDS) and cfg["order"]==list(VARIANTS) and cfg["test_authorized"] is False
    from scripts.visibility.check import verify
    from scripts.visibility.observe import collect,ultralytics
    assert ultralytics.__version__=="8.4.192"
    verify()
    collect(True)
    for ds in DATA:
        verify_data(ds)
    pre=digest(ROOT/"weights/yolo11n.pt")
    assert pre==read_json(ROOT/"evidence/baseline.json")["weights"]["weights/yolo11n.pt"]
    library=Path(ultralytics.__file__).parent
    references={}
    for ds in DATA:
        for s in SEEDS:
            for method in ("r0","direct","dspan","fullspan"):
                n=f"{ds}_{method}_s{s}"
                folder=RUNS/n
                rec=read_json(folder/"record.json")
                m=read_json(folder/"validation/metrics.json")
                assert rec["status"]=="completed" and rec["epochs"]==100 and rec["spec"]["pretrained"]==pre
                assert rec["spec"]["recipe"]==yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf-8"))
                assert digest(folder/"weights/best.pt")==rec["best_sha256"]==m["sha256"]
                references[n]={p:digest(folder/p) for p in ("record.json","transfer.json","validation/metrics.json","validation/predictions.json.gz","results.csv")}
                assert m["max_native_ap_error"]<1.e-7
    item=dict(time=now(),files={f:digest(ROOT/f) for f in FILES},config=cfg,
              library={f:digest(library/f) for f in DEP},pretrained=pre,references=references,plan=PASSES,
              old_runs=148,eligibility="NEU first, GC10 only if the NEU 3-seed mean meets both accuracy endpoints.",
              controls="Only after both datasets meet the endpoints. No other training settings.",
              test_authorized=False)
    with LOCK.open("x",encoding="utf-8") as f:
        json.dump(item,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(now(),"new data-only study locked",digest(LOCK),flush=True)


def verify_lock(live=True):
    lock=read_json(LOCK)
    assert lock["plan"]==list(PASSES) and lock["test_authorized"] is False and set(lock["files"])==set(FILES)
    for rel,sha in lock["files"].items():
        assert digest(ROOT/rel)==sha,rel
    assert yaml.safe_load(PLAN.read_text("utf-8"))==lock["config"]
    if live:
        library=ROOT/".venv/Lib/site-packages/ultralytics"
        for rel,h in lock["library"].items():
            assert digest(library/rel)==h,rel
        assert digest(ROOT/"weights/yolo11n.pt")==lock["pretrained"]
    for n,files in lock["references"].items():
        for rel,h in files.items():
            assert digest(RUNS/n/rel)==h,(n,rel)
    return lock


def endpoints(n):
    g=read_json(RUNS/n/"validation/metrics.json")["groups"]
    return {"all":g["all"]["macro_ap"],"slender":g["slender"]["weighted_ap"],"other":g["other"]["weighted_ap"]}


def evidence(name):
    ds,v,s=identity(name)
    folder=RUNS/name
    audit=read_json(folder/"crop_audit.json")
    assert audit["lock"]==digest(LOCK) and audit["name"]==name
    for rel,h in audit["files"].items():
        assert digest(folder/rel)==h,(name,rel)
    assert audit["epochs"]==100 and audit["batches_with_crop"]==90*(81 if ds=="neu" else 115)
    base=endpoints(f"{ds}_r0_s{s}")
    scores=endpoints(name)
    return dict(name=name,dataset=ds,variant=v,seed=s,scores=scores,delta={k:100*(scores[k]-base[k]) for k in base})


def status(live=True):
    verify_lock(live)
    done=[]
    means={}
    def stop(reason,next_run=None):
        omitted=set(PASSES)-{i["name"] for i in done}
        if next_run:
            omitted.remove(next_run)
        assert not any((RUNS/n).exists() for n in omitted)
        return dict(completed=done,means=means,result=reason,next_run=next_run)
    for v in VARIANTS:
        for ds in DATA:
            rows=[]
            for seed in SEEDS:
                n=f"vc_{ds}_{v}_s{seed}"
                if not (RUNS/n/"crop_audit.json").is_file():
                    return stop("pending",n)
                r=evidence(n)
                done.append(r)
                rows.append(r["delta"])
            m={k:mean(r[k] for r in rows) for k in rows[0]}
            means[f"{ds}_{v}"]=m
            if v=="axis" and not (m["all"]>=0 and m["slender"]>0):
                return stop("stop_"+ds)
    return stop("complete")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("lock","status"))
    action=p.parse_args().action
    if action=="lock":
        freeze()
    else:
        state=status()
        print("completed",len(state["completed"]),state["means"],state["result"],state["next_run"])
