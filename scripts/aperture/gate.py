"""Signed NEU-only study. Point differences use five baseline seeds and no seed pairing."""
import argparse,json,yaml
from scripts.transverse.gate import (ROOT,RUNS,SEEDS,LOCK as PRIOR,FILES as ORIGINAL,library,
        verify_data,history,now,digest,read_json,METRIC,reference,bank as original_bank)
REPORT=ROOT/"reports/aperture"
WORK=RUNS/"aperture"
CONFIG=ROOT/"configs/aperture/experiment.yaml"
LOCK=REPORT/"study_lock.json"
PROTOCOL=ROOT/"reports/protocol"
MODES=("keep","off","free","swap")
DATA=("neu",)
PASSES=tuple(f"apw_neu_{v}_s{s}" for v in MODES for s in SEEDS)
DOCS=("reports/protocol/R0五种子比较预设.md","configs/protocol/r0_five_seed.yaml",
 "reports/protocol/r0_stats.json","reports/protocol/r0_readouts.csv","reports/protocol/五种子实测.md",
 "runs/protocol/neu_r0_best.npy","runs/protocol/neu_r0_last.npy","configs/aperture/experiment.yaml",
 "reports/aperture/投影原理.md","reports/aperture/训练图预设.md","reports/aperture/训练图结果.md",
 "reports/aperture/pilot.json","reports/aperture/pilot_lock.json","reports/aperture/frames.csv","reports/aperture/objects.csv",
 "reports/aperture/研究预设.md","models/aperture/space.py","reports/bandwidth/study_lock.json","reports/bandwidth/tied/decision.json",
 "reports/aperture/preflight.json","reports/transverse/study_lock.json","reports/rim/study_lock.json",
 "reports/flexure/study_lock.json","models/aperture/mix.py","models/repay/mean.py",
 "scripts/rim/verify_events.py","scripts/repay/verify_events.py","scripts/audit_checkpoints.py",
 "scripts/last_checkpoint.py","scripts/mechanism.py","scripts/r0_extra.py","scripts/sensitivity/baseline.py",
 "scripts/sensitivity/r0_mean.py","scripts/sensitivity/joint.py","scripts/sensitivity/readout.py",
 "scripts/sensitivity/last.py","scripts/sensitivity/decision.py")
FILES=tuple(dict.fromkeys(ORIGINAL+DOCS+tuple("scripts/aperture/"+k+".py" for k in
      ("__init__","gate","trial","audit","check","series","prepare","pilot","sanity"))))

def identity(n):
    assert n in PASSES
    _,ds,v,s=n.split("_")
    return ds,v,int(s[1:])

def bank(n):
    ds,_,s=identity(n)
    return original_bank(f"tv_{ds}_ordinary_s{s}")

def arm(n):return read_json(LOCK)["spec"]["versions"][identity(n)[1]]

def pilot_files():
    """Preserve the signed pilot inputs, verifying the single relocated training path separately."""
    files=[]
    r=read_json(REPORT/"pilot.json")
    assert r["proceed"] and r["lock"]==digest(REPORT/"pilot_lock.json")
    for f,k in read_json(REPORT/"pilot_lock.json")["files"].items():
        source=ROOT/f
        if f=="configs/neu.yaml":
            source=ROOT/"archive/frozen"/f
            old=yaml.safe_load(source.read_text('utf-8-sig'))
            new=yaml.safe_load((ROOT/f).read_text('utf-8-sig'))
            assert new["path"]==(ROOT/"data/neu").as_posix()
            old["path"]=new["path"]
            assert old==new and "test" not in new
            files.append(ROOT/f)
        assert digest(source)==k,f
        files.append(source)
    return files

def inputs():
    files=[ROOT/f for f in FILES]+pilot_files()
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
        base=bank(f"apw_neu_keep_s{s}")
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
    from scripts.bandwidth.gate import status as previous
    assert previous()["result"] in ("stop_neu","uncertain_neu")
    from scripts.rim.gate import status as rim
    from scripts.flexure.gate import status as flexure
    assert rim()["result"]==flexure()["result"]=="stop_neu"
    from scripts.sensitivity.decision import validate_protocol
    validate_protocol()
    spec=yaml.safe_load(CONFIG.read_text("utf8"))
    assert spec["dataset"]=="neu" and spec["seeds"]==list(SEEDS) and spec["baseline_seeds"]==[42,43,44,45,46]
    assert spec["order"]==list(MODES) and spec["readout"]=="uniform_epoch"
    assert spec["test_access"] is False and spec["recovery_epochs"]==60 and spec["texture_epochs"]==50
    assert all(spec["versions"][v]==dict(parent="r0",loss="span",compression="depthwise",objective=v) for v in MODES)
    pf=read_json(REPORT/"preflight.json")
    assert len(pf["values"])==4 and len(pf["states"])==12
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
            n=f"apw_neu_{v}_s{s}"
            d=RUNS/n
            if not (d/"aperture_audit.json").is_file():return finish("pending",n)
            a=read_json(d/"aperture_audit.json")
            assert a["lock"]==digest(LOCK) and a["name"]==n and a["epochs"]==60
            for f,h in a["files"].items():assert digest(ROOT/f)==h,f
            done.append(n)
        if v=="keep":
            decision=REPORT/"keep/decision.json"
            if not decision.is_file():return finish("requires_analysis")
            from scripts.sensitivity.decision import confirm
            r=confirm(REPORT,v,"apw_neu_keep","aperture")
            if not r["magnitude_pass"]:return finish("stop_neu")
            if not r["direction_supported"]:return finish("uncertain_neu")
    return finish("complete")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("lock","status"))
    if p.parse_args().command=="lock":freeze()
    else:print(status())
