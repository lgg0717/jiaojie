"""Signed NEU-only study. Point differences use five baseline seeds and no seed pairing."""
import argparse,json,yaml
from scripts.transverse.gate import (ROOT,RUNS,SEEDS,LOCK as PRIOR,FILES as ORIGINAL,library,
        verify_data,history,now,digest,read_json,METRIC,reference,bank as original_bank)
REPORT=ROOT/"reports/bandwidth"
WORK=RUNS/"bandwidth"
CONFIG=ROOT/"configs/bandwidth/experiment.yaml"
LOCK=REPORT/"study_lock.json"
PROTOCOL=ROOT/"reports/protocol"
MODES=("tied","span","fixed")
DATA=("neu",)
PASSES=tuple(f"bw_neu_{v}_s{s}" for v in MODES for s in SEEDS)
DOCS=("reports/protocol/R0五种子比较预设.md","configs/protocol/r0_five_seed.yaml",
 "reports/protocol/r0_stats.json","reports/protocol/r0_readouts.csv","reports/protocol/五种子实测.md",
 "runs/protocol/neu_r0_best.npy","runs/protocol/neu_r0_last.npy","configs/bandwidth/experiment.yaml",
 "reports/bandwidth/距离重分配.md","reports/bandwidth/刻度检查预设.md","reports/bandwidth/刻度检查.md",
 "reports/bandwidth/dry.json","reports/bandwidth/dry_lock.json","reports/bandwidth/movement.csv",
 "reports/bandwidth/研究预设.md","reports/bandwidth/与旧网格的区别.md","scripts/attain/probe.py",
 "reports/cosection/study_lock.json","reports/cosection/shared/decision.json","models/grid.py",
 "reports/bandwidth/preflight.json","reports/transverse/study_lock.json","reports/rim/study_lock.json",
 "reports/flexure/study_lock.json","models/bandwidth/codec.py","models/repay/mean.py",
 "scripts/rim/verify_events.py","scripts/repay/verify_events.py","scripts/audit_checkpoints.py",
 "scripts/last_checkpoint.py","scripts/mechanism.py","scripts/r0_extra.py","scripts/sensitivity/baseline.py",
 "scripts/sensitivity/r0_mean.py","scripts/sensitivity/joint.py","scripts/sensitivity/readout.py",
 "scripts/sensitivity/last.py","scripts/sensitivity/decision.py")
FILES=tuple(dict.fromkeys(ORIGINAL+DOCS+tuple("scripts/bandwidth/"+k+".py" for k in
      ("__init__","gate","trial","audit","check","series","prepare","dry","sanity"))))

def identity(n):
    assert n in PASSES
    _,ds,v,s=n.split("_")
    return ds,v,int(s[1:])

def bank(n):
    ds,_,s=identity(n)
    return original_bank(f"tv_{ds}_ordinary_s{s}")

def arm(n):return read_json(LOCK)["spec"]["versions"][identity(n)[1]]

def inputs():
    files=[ROOT/f for f in FILES]
    r=read_json(REPORT/"dry.json")
    assert r["proceed"] and r["lock"]==digest(REPORT/"dry_lock.json")
    for f,k in read_json(REPORT/"dry_lock.json")["files"].items():
        assert digest(ROOT/f)==k,f
        files.append(ROOT/f)
    pr=read_json(PROTOCOL/"r0_stats.json")
    for row in pr["records"]:
        path=RUNS/row["name"]
        sub=path/("validation" if row["role"]=="best" else "last_validation")
        for k,p in (("metrics",sub/"metrics.json"),("predictions",sub/"predictions.json.gz"),
                    ("weight",path/"weights"/(row["role"]+".pt"))):
            assert digest(p)==row[k]
            files.append(p)
        files.append(path/"record.json")
    for s in SEEDS:
        base=bank(f"bw_neu_tied_s{s}")
        files.extend(base/p for p in ("initial.pt","moments.npz","summary.json"))
        files.append(RUNS/f"tv_neu_ordinary_s{s}/transverse_audit.json")
        files.extend(RUNS/f"tv_neu_joint_s{s}/coverage/epoch{e:03d}.json" for e in range(1,61))
        for pre in ("rm_neu_rim","fx_neu_bend","xr_neu_flat","xp_neu_excess"):
            d=RUNS/f"{pre}_s{s}"
            files.extend(d/f for f in ("record.json","validation/metrics.json","validation/predictions.json.gz"))
            assert read_json(d/"record.json")["status"]=="completed"
        assert read_json(RUNS/f"xr_neu_flat_s{s}/transfer.json")["initial_state_sha256"]==read_json(base/"summary.json")["initial_state_sha256"]
    return {f.relative_to(ROOT).as_posix():digest(f) for f in files}

def freeze():
    assert not LOCK.exists() and not any((RUNS/n).exists()for n in PASSES)
    from scripts.cosection.gate import status as previous
    assert previous()["result"] in ("stop_neu","uncertain_neu")
    from scripts.rim.gate import status as rim
    from scripts.flexure.gate import status as flexure
    assert rim()["result"]==flexure()["result"]=="stop_neu"
    from scripts.sensitivity.decision import validate_protocol
    validate_protocol()
    spec=yaml.safe_load(CONFIG.read_text("utf8"))
    assert spec["dataset"]=="neu" and spec["seeds"]==list(SEEDS) and spec["baseline_seeds"]==[42,43,44,45,46]
    assert spec["order"]==list(MODES) and spec["readout"]=="uniform_epoch"
    assert spec["test_access"] is False and spec["recovery_epochs"]==60
    assert all(spec["versions"][v]==dict(parent="r0",loss=v,compression="depthwise",objective=v) for v in MODES)
    pf=read_json(REPORT/"preflight.json")
    assert len(pf["values"])==3 and len(pf["states"])==9
    assert all(digest(ROOT/p)==h for p,h in pf["code"].items())
    verify_data("neu")
    st=dict(time=now(),spec=spec,files=inputs(),library=library(),order=PASSES,previous=digest(PRIOR),testing=False)
    with LOCK.open("x",encoding="utf8")as f:json.dump(st,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(st["time"],digest(LOCK),"locked",flush=True)

def verify_lock(live=True):
    st=read_json(LOCK)
    assert st["testing"] is False and st["order"]==list(PASSES)
    assert st["spec"]==yaml.safe_load(CONFIG.read_text("utf8"))
    assert set(FILES)<=set(st["files"])
    for k,h in st["files"].items():assert digest(ROOT/k)==h,k
    if live:assert library()==st["library"]
    return st

def status(live=True):
    verify_lock(live)
    done=[]
    def finish(result,next_run=None):
        assert not any((RUNS/n).exists()for n in set(PASSES)-set(done)-{next_run})
        return dict(result=result,next_run=next_run,completed=done)
    for v in MODES:
        for s in SEEDS:
            n=f"bw_neu_{v}_s{s}"
            d=RUNS/n
            if not (d/"bandwidth_audit.json").is_file():return finish("pending",n)
            a=read_json(d/"bandwidth_audit.json")
            assert a["lock"]==digest(LOCK) and a["name"]==n and a["epochs"]==60
            for f,h in a["files"].items():assert digest(ROOT/f)==h,f
            done.append(n)
        if v=="tied":
            decision=REPORT/"tied/decision.json"
            if not decision.is_file():return finish("requires_analysis")
            from scripts.sensitivity.decision import confirm
            r=confirm(REPORT,v,"bw_neu_tied","bandwidth")
            if not r["magnitude_pass"]:return finish("stop_neu")
            if not r["direction_supported"]:return finish("uncertain_neu")
    return finish("complete")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("lock","status"))
    if p.parse_args().command=="lock":freeze()
    else:print(status())
