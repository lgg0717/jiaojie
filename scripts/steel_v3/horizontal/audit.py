"""Verify the registered runs, resulting tables, paired timing and original documents."""
from .base import *
import statistics as stats
import csv,sys,math
from datetime import datetime


def audit_runs():
    data=[]
    deps=[Path(__file__),LOCK,B.OUT/"optimization.csv"]
    config=yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf8"))
    lock=check()
    for d in DATASETS:
        assert splits(d)==lock["split_checks"][d]
    for d,m,s in JOBS:
        run=finished(d,m,s)
        rec=C.load(done(d,m,s))
        deps.append(done(d,m,s))
        assert datetime.fromisoformat(rec["started"])>=datetime.fromisoformat(lock["created"])
        args=yaml.safe_load((run/"args.yaml").read_text("utf8"))
        assert args["seed"]==s and args["model"]==CFG[m] and Path(args["pretrained"]).resolve()==START[m]
        assert Path(args["data"]).resolve()==ROOT/f"configs/{d}.yaml"
        for k,v in config.items():
            assert str(args[k])==str(v) if k=="device" else args[k]==v,(d,m,s,k,v,args[k])
        rows=B.read_csv(run/"results.csv")
        assert [int(r["epoch"]) for r in rows]==list(range(1,101))
        alerts={str(r["epoch"]):[k for k,v in r.items() if not math.isfinite(float(v))]
                for r in rows if any(not math.isfinite(float(v)) for v in r.values())}
        assert alerts==rec.get("validation_loss_alerts",{})
        if alerts:
            assert all(set(cols)<={"val/box_loss","val/cls_loss","val/dfl_loss"} for cols in alerts.values())
            assert all(int(i)<100 and float(rows[int(i)-1]["metrics/mAP50-95(B)"])<rec["best_fitness"] for i in alerts)
            for role in ("best","last"):
                q=rec["postcheck"][role]
                assert q["finite_weights"] and q["finite_fp32"] and q["frames"]==COUNTS[d][1]
        assert abs(rec["best_fitness"]-max(float(x["metrics/mAP50-95(B)"]) for x in rows))<1e-4
        tr=C.load(run/"transfer.json")
        data.append(dict(ds=d,arm=m,seed=s,epochs=len(rows),csv_best_epoch=rec["best_epoch_csv"],
            train_seconds=rec["csv_seconds"],wall_seconds=rec["seconds"],peak_allocated_gb=rec["peak_bytes"]/1e9,
            validation_loss_alert_epochs="|".join(alerts),parameters=tr["parameters"],loaded_parameters=tr["loaded_parameters"],
            loaded_fraction=tr["loaded_parameters"]/tr["parameters"],initial_sha256=tr["initial_sha256"],
            best_sha256=C.sha(run/"weights/best.pt"),last_sha256=C.sha(run/"weights/last.pt"),dir=B.rel(run)))
    assert len(data)==18 and len(set(x["best_sha256"] for x in data))==18
    B.save_csv(OUT/"training.csv",data)
    history=B.read_csv(B.OUT/"optimization.csv")
    costs=[]
    for d in DATASETS:
        for arm in ["R0","S","fold_teacher","fold_student","fold_inner","local_gain",*METHODS]:
            if arm in METHODS:
                rows=[x for x in data if x["ds"]==d and x["arm"]==arm]
                elapsed=[x["train_seconds"] for x in rows]
            else:
                rows=[x for x in history if x["ds"]==d and x["component"]==arm and
                      (arm!="local_gain" or x["fold"]=="full")]
                elapsed=[float(x["seconds"]) for x in rows]
            assert len(rows)==(5 if d=="neu" and arm=="R0" else 3)
            costs.append(dict(ds=d,component=arm,runs=len(rows),total_epochs=sum(int(x["epochs"]) for x in rows),
                recorded_hours=sum(elapsed)/3600,mean_minutes=stats.mean(elapsed)/60))
    B.save_csv(OUT/"costs.csv",costs)
    deps.extend([OUT/"training.csv",OUT/"costs.csv"])
    C.save(OUT/"training_check.json",dict(runs=len(data),epochs=sum(x["epochs"] for x in data),files=C.hashes(deps)))
    print("PASS | 18 x 100 epochs, matched hyperparameters, 36 checkpoints",flush=True)


def validate():
    check()
    train=C.load(OUT/"training_check.json")
    C.check(train["files"])
    assert train["epochs"]==1800 and train["runs"]==18
    for j in JOBS:
        finished(*j)
    deps=[Path(__file__),LOCK,OUT/"training_check.json",OUT/"timing.json",OUT/"release_check.json"]
    release=C.load(OUT/"release_check.json")
    C.check(release["files"])
    assert release["sha256"]=={p.name:C.sha(p) for p in START.values()}
    table=B.read_csv(OUT/"timing.csv")
    assert len(table)==12 and all(0<float(x["p50_ms"])<=float(x["p95_ms"]) for x in table)
    C.check(C.load(OUT/"timing.json")["files"])
    previous=OUT.parent/"coil/final_check.json"
    C.check(C.load(previous)["files"])
    deps.append(previous)
    for d in DATASETS:
        for role in ("best","last"):
            here=OUT/d/role
            doc=here/"verified.json"
            deps.append(doc)
            C.check(C.load(doc)["files"])
            data=B.read_csv(here/"individual.csv")
            means=B.read_csv(here/"means.csv")
            assert len(means)==7 and len(data)==(23 if d=="neu" else 21)
            lookup={x["arm"]:x for x in means}
            for row in means:
                rows=[x for x in data if x["arm"]==row["arm"]]
                assert len(rows)==int(row["n"])
                assert [int(x["seed"]) for x in rows]==list(range(42,42+len(rows)))
                for metric in ("map50","all","slender","slender_without_dominant","other","slender_r50","fp_per_image"):
                    values=[float(x[metric]) for x in rows]
                    assert abs(stats.mean(values)-float(row[metric]))<1e-9
                    assert abs(stats.stdev(values)-float(row[metric+"_sd"]))<1e-9
            contrasts=B.read_csv(here/"contrasts.csv")
            assert len(contrasts)==30
            for c in contrasts:
                assert int(c["valid"])>4950 and float(c["low"])<=float(c["high"])
                if c["metric"] in lookup["D3"]:
                    metric=c["metric"]
                    delta=float(lookup["D3"][metric])-float(lookup[c["right"]][metric])
                    assert abs(delta-float(c["diff"]))<1e-9
    return deps


if __name__=="__main__":
    if sys.argv[1:]==["train"]:
        audit_runs()
    else:
        deps=validate()
        if sys.argv[1:]==["seal"]:
            C.lock(OUT/"audit.json",[*deps,OUT/"横向对照结果.md",OUT/"README.md"],
                   epochs=1800,runs=18,readouts=88,independent_test=False)
        assert sys.argv[1:] in ([],["seal"])
        C.check(C.load(OUT/"audit.json")["files"])
        print("PASS | two development datasets, 88 readouts, original paper and response intact.")
