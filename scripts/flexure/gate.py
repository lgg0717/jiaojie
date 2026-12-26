"""Protocol fixed after observing the previous three-seed controls. New, independent objective."""
import argparse,json,yaml
from pathlib import Path
from statistics import mean
from scripts.transverse.gate import (ROOT,RUNS,DATA,SEEDS,REPORT as PRIOR,LOCK as PRIOR_LOCK,FILES as ORIGINAL,library,
    verify_data,endpoints,history,now,digest,read_json,METRIC,reference,verify_lock as previous_lock,bank as original_bank)
REPORT=ROOT/"reports/flexure"
WORK=RUNS/"flexure"
LOCK=REPORT/"study_lock.json"
PLAN=ROOT/"configs/flexure/experiment.yaml"
CONFIGS=MODES=("bend","stretch","drift")
PASSES=tuple(f"fx_{ds}_{v}_s{s}" for v in MODES for ds in DATA for s in SEEDS)
MORE=("scripts/flexure/probe.py","scripts/flexure/check_geometry.py","reports/flexure/保框弯曲预设.md",
      "reports/flexure/保框弯曲结果.md","reports/flexure/subgroups.csv","reports/flexure/measurements.csv","reports/flexure/receipt.json",
      "reports/flexure/geometry.json","scripts/flexure/analysis.py","scripts/flexure/primary.py","scripts/flexure/summary.py",
      "scripts/transverse/verify_events.py","models/flexure/bend.py","models/flexure/record.py",
      "scripts/occupancy/probe.py","scripts/midpoint/probe.py","reports/complement/算力决策.md",
      "reports/consensus/study_lock.json","reports/consensus/primary/双库主结果.md","reports/binstrip/study_lock.json",
      "reports/consensus/primary/neu/endpoints.json","reports/consensus/primary/gc10/endpoints.json",
      "models/flexure/__init__.py","scripts/flexure/__init__.py","scripts/flexure/gate.py",
      "scripts/flexure/check.py","scripts/flexure/prepare.py","scripts/flexure/trial.py","scripts/flexure/series.py",
      "scripts/flexure/verify_events.py","scripts/flexure/audit.py","configs/flexure/experiment.yaml",
      "reports/flexure/研究预设.md","reports/flexure/动机.md","reports/flexure/preflight.json","reports/transverse/study_lock.json",
      "reports/transverse/results.json","reports/transverse/runs.csv","reports/transverse/feature_targets.csv")
FILES=tuple(dict.fromkeys(ORIGINAL+MORE+tuple(f"runs/{name}/{ds}_{s}.npz" for name in ("flexure","occupancy") for ds in DATA for s in SEEDS)))

def identity(n):
    assert n in PASSES
    _,ds,v,s=n.split("_")
    return ds,v,int(s[1:])

def arm(n):
    return read_json(LOCK)["spec"]["versions"][identity(n)[1]]

def bank(n):
    ds,_,s=identity(n)
    return original_bank(f"tv_{ds}_joint_s{s}")

def freeze():
    assert not LOCK.exists() and not any((RUNS/n).exists() for n in PASSES)
    assert read_json(ROOT/"reports/consensus/study_lock.json")["testing"] is False
    receipt=read_json(REPORT/"receipt.json")
    assert receipt["eligible"] and all(digest(ROOT/k)==v for k,v in receipt["files"].items())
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
        assert w==dict(parent="fullspan",loss="span",compression="depthwise",objective=v)
    assert not plan["test_access"] and not plan["allow_external"]
    assert (plan["source_epochs"],plan["recovery_epochs"])==(100,60)
    pre=read_json(REPORT/"preflight.json")
    assert len(pre["values"])==6 and all(digest(ROOT/k)==v for k,v in pre["code"].items())
    parents=dict(prev["references"])
    for ds in DATA:
        verify_data(ds)
        for s in SEEDS:
            for v in ("joint","isotropic","plain","along"):
                n=f"tv_{ds}_{v}_s{s}"
                p=RUNS/n
                assert digest(p/"transverse_audit.json")==audit[n]
                keep=["record.json","transverse_audit.json","validation/metrics.json","validation/predictions.json.gz","weights/best.pt"]
                proof=read_json(p/"transverse_audit.json")
                if v=="joint":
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
    proof=dict(time=now(),files={k:digest(ROOT/k) for k in FILES},library=library(),spec=plan,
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
    proof=read_json(RUNS/n/"flexure_audit.json")
    assert proof["lock"]==digest(LOCK) and proof["name"]==n and proof["epochs"]==60
    for f,h in proof["files"].items():
        assert digest(ROOT/f)==h,f
    scores=endpoints(n)
    ref=endpoints(reference(ds,"r0",s))
    base={r:endpoints(f"tv_{ds}_{r}_s{s}") for r in ("joint","isotropic","plain","along")}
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
            rows=[]
            for s in SEEDS:
                n=f"fx_{ds}_{v}_s{s}"
                if not (RUNS/n/"flexure_audit.json").exists():
                    return finish("pending",n)
                row=evidence(n)
                rows.append(row)
                done.append(row)
            m={k:mean(x["delta"][k] for x in rows) for k in ("slender","all","other")}
            means[ds+"_"+v]=m
            for r in ("joint","isotropic","plain","along"):
                for f in ("slender","all"):
                    m[r+"_"+f]=mean(x["contrast"][r][f] for x in rows)
            if v=="bend" and not (m["slender"]>=1 and m["all"]>=0 and all(r["budget"] for r in rows)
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
