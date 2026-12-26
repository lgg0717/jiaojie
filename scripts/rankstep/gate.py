"""Protocol fixed after observing the previous three-seed controls. New, independent objective."""
import argparse,json,yaml
from pathlib import Path
from statistics import mean
from scripts.transverse.gate import (ROOT,RUNS,DATA,SEEDS,REPORT as PRIOR,LOCK as PRIOR_LOCK,FILES as ORIGINAL,library,
    verify_data,endpoints,history,now,digest,read_json,METRIC,reference,verify_lock as previous_lock,bank as original_bank)
REPORT=ROOT/"reports/rankstep"
WORK=RUNS/"rankstep"
LOCK=REPORT/"study_lock.json"
PLAN=ROOT/"configs/rankstep/experiment.yaml"
CONFIGS=MODES=("cross","off","along","both")
PASSES=tuple(f"rk_{ds}_{v}_s{s}" for v in MODES for ds in DATA if (v!="off" or ds=="gc10") for s in SEEDS)
MORE=tuple("scripts/rankstep/"+k+".py" for k in ("__init__","gate","trial","audit","check","verify_events","series","prepare"))+(
      "scripts/rankstep/unit.py","scripts/rankstep/gradients.py","scripts/rankstep/score.py",
      "reports/rankstep/校准预设.md","reports/rankstep/方法推导.md","reports/rankstep/calibration_lock.json",
      "reports/rankstep/result42.json","reports/rankstep/resultall.json","reports/rankstep/layers42.csv","reports/rankstep/layersall.csv",
      "reports/rankstep/跨来源42.md","reports/rankstep/跨来源all.md","reports/sublattice/study_lock.json",
      "models/rankstep/__init__.py","models/rankstep/metric.py","models/rankstep/update.py",
      "models/repay/mean.py","models/exposure/average.py","scripts/repay/verify_events.py","reports/repay/study_lock.json",
      "reports/complement/算力决策.md","reports/consensus/study_lock.json","reports/consensus/primary/双库主结果.md",
      "reports/reassessment/neu/comparison.json","reports/reassessment/neu/crossed.json",
      "reports/reassessment/readout_lock.json","scripts/reassessment/replay.py","reports/exposure/study_lock.json",
      "reports/rankstep/研究预设.md","reports/attain/门槛检查.md","configs/rankstep/experiment.yaml",
      "reports/rankstep/preflight.json","reports/transverse/study_lock.json","reports/transverse/results.json",
      "scripts/transverse/prepare.py","scripts/transverse/initialize.py","models/transverse/loss.py","models/transverse/projection.py")
ARTIFACTS=tuple(f"runs/rankstep/{ds}_{s}/{part}"for ds in DATA for s in SEEDS for part in ("capture.json","products.npz"))
FILES=tuple(dict.fromkeys(ORIGINAL+MORE+ARTIFACTS))

def identity(n):
    assert n in PASSES
    _,ds,v,s=n.split("_")
    return ds,v,int(s[1:])

def arm(n):
    return read_json(LOCK)["spec"]["versions"][identity(n)[1]]

def bank(n):
    ds,_,s=identity(n)
    return original_bank(f"tv_{ds}_ordinary_s{s}")

def freeze():
    assert not LOCK.exists() and not any((RUNS/n).exists() for n in PASSES)
    assert read_json(ROOT/"reports/consensus/study_lock.json")["testing"] is False
    receipt=read_json(REPORT/"resultall.json")
    assert receipt["eligible"] and receipt["lock"]==digest(REPORT/"calibration_lock.json")
    assert all(digest(ROOT/k)==v for k,v in read_json(REPORT/"calibration_lock.json")["files"].items())
    assert len(receipt["rows"])==6
    for row in receipt["rows"]:
        folder=WORK/f"{row['dataset']}_{row['seed']}"
        assert digest(folder/"capture.json")==row["capture"]
        assert digest(folder/"products.npz")==read_json(folder/"capture.json")["products"]
    from scripts.sublattice.gate import status as previous
    earlier=previous()
    assert earlier["result"] in ("stop_neu","stop_gc10","stop_gc10_off") or (
        earlier["result"]=="complete" and any(earlier["means"][ds+"_short"]["slender"]<=earlier["means"][ds+"_"+v]["slender"]
        for ds in DATA for v in ("parent","whole")))
    prev=previous_lock()
    old=read_json(PRIOR/"results.json")
    assert old["outcome"]=="complete" and old["lock"]==digest(PRIOR_LOCK)
    audit={r["name"]:r["audit"] for r in old["trials"]}
    assert len(audit)==36
    plan=yaml.safe_load(PLAN.read_text("utf-8"))
    assert list(DATA)==plan["datasets"] and list(SEEDS)==plan["seeds"]
    assert list(MODES)==plan["order"]==list(plan["versions"])
    assert plan["minimum_aspect"]==4 and plan["source_selection"]=="standard_best"
    for v,w in plan["versions"].items():
        assert w==dict(parent="r0",loss="span",compression="depthwise",objective=v)
    assert not plan["test_access"] and not plan["allow_external"]
    assert (plan["source_epochs"],plan["recovery_epochs"])==(100,60)
    pre=read_json(REPORT/"preflight.json")
    assert plan["readout"]=="uniform_epoch" and len(pre["values"])==8 and all(digest(ROOT/k)==v for k,v in pre["code"].items())
    parents=dict(prev["references"])
    for ds in DATA:
        verify_data(ds)
        for s in SEEDS:
            for v in ("joint","isotropic","plain","along","ordinary"):
                n=f"tv_{ds}_{v}_s{s}"
                p=RUNS/n
                assert digest(p/"transverse_audit.json")==audit[n]
                keep=["record.json","transverse_audit.json","validation/metrics.json","validation/predictions.json.gz","weights/best.pt"]
                proof=read_json(p/"transverse_audit.json")
                if v in ("joint","ordinary"):
                    keep+=["coverage/epoch%03d.json"%k for k in range(1,61)]
                    for item in ("initial.pt","moments.npz","summary.json"):
                        f=original_bank(n)/item
                        assert digest(f)==proof["files"][f.relative_to(ROOT).as_posix()]
                parents[n]={k:digest(p/k) for k in keep}
                assert all(k=="transverse_audit.json" or proof["files"]["runs/"+n+"/"+k]==checksum for k,checksum in parents[n].items())
            n=f"cp_{ds}_shared_s{s}"
            p=RUNS/n
            pr=read_json(p/"consensus_audit.json")
            assert pr["lock"]==digest(ROOT/"reports/consensus/study_lock.json")
            parents[n]={k:digest(p/k) for k in ("consensus_audit.json","validation/metrics.json","validation/predictions.json.gz")}
            for f,h in parents[n].items():
                assert f=="consensus_audit.json" or pr["files"][f"runs/{n}/{f}"]==h
    comp=read_json(ROOT/"reports/reassessment/neu/comparison.json")
    for seed in SEEDS:
        for key in (f"xp_neu_excess_s{seed}", f"xr_neu_flat_s{seed}"):
            p=RUNS/key
            receipt=ROOT/f'reports/reassessment/replay/{key}.json'
            assert digest(receipt)==comp["proof"][key]["receipt"]
            r=read_json(receipt)
            assert all(digest(ROOT/file)==sha for file,sha in r["files"].items())
            init=read_json(p/"transfer.json")
            assert init["initial_state_sha256"]==read_json(original_bank(f"tv_neu_ordinary_s{seed}")/"summary.json")["initial_state_sha256"]
            parents[key]={k:digest(p/k) for k in ("transfer.json","validation/metrics.json","weights/best.pt","validation/predictions.json.gz","record.json")}
    proof=dict(time=now(),prior_result=earlier["result"],files={k:digest(ROOT/k) for k in FILES},library=library(),spec=plan,
               references=parents,order=PASSES,testing=False,previous=digest(PRIOR_LOCK))
    with LOCK.open("x",encoding="utf8") as f:
        json.dump(proof,f,indent=2,ensure_ascii=False,allow_nan=False)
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
    proof=read_json(RUNS/n/"rankstep_audit.json")
    assert proof["lock"]==digest(LOCK) and proof["name"]==n and proof["epochs"]==60
    for f,h in proof["files"].items():
        assert digest(ROOT/f)==h,f
    scores=endpoints(n)
    ref=endpoints(reference(ds,"r0",s))
    base={r:endpoints(f"tv_{ds}_{r}_s{s}") for r in ("joint","isotropic","plain","along")}
    if ds=="neu":
        base.update(off=endpoints(f"xr_neu_flat_s{s}"),published=endpoints(f"xp_neu_excess_s{s}"))
    comparison={r:{k:100*(scores[k]-ref2[k]) for k in scores} for r,ref2 in base.items()}
    return dict(name=n,dataset=ds,seed=s,variant=v,scores=scores,contrast=comparison,delta={k:100*(scores[k]-ref[k]) for k in scores},
                budget=proof["budget"])


def status(live=True):
    verify_lock(live=live)
    done,means=[],{}
    def finish(result,next_run=None):
        forbidden=set(PASSES)-{r["name"] for r in done}
        if next_run:
            forbidden.remove(next_run)
        assert not any((RUNS/n).exists() for n in forbidden)
        return dict(result=result,next_run=next_run,completed=done,means=means)
    for v in CONFIGS:
        for ds in DATA:
            if ds=="neu" and v=="off":continue
            rows=[]
            for s in SEEDS:
                n=f"rk_{ds}_{v}_s{s}"
                if not (RUNS/n/"rankstep_audit.json").exists():
                    return finish("pending",n)
                row=evidence(n)
                rows.append(row)
                done.append(row)
            m={k:mean(x["delta"][k] for x in rows) for k in ("slender","all","other")}
            means[ds+"_"+v]=m
            for r in rows[0]["contrast"]:
                for f in ("slender","all"):
                    m[r+"_"+f]=mean(x["contrast"][r][f] for x in rows)
            if ds=="neu" and v=="cross" and min(m["off_slender"],m["published_slender"])<=0:
                return finish("stop_neu")
            if v=="off" and means["gc10_cross"]["slender"]-m["slender"]<=0:
                return finish("stop_gc10_off")
            if v=="cross" and not (m["slender"]>=1 and m["all"]>=0 and all(r["budget"] for r in rows)
                                    and sum(sorted(row["delta"]["slender"] for row in rows)[:2])>0
                                    and m["isotropic_slender"]>0 and m["joint_slender"]>0):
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
