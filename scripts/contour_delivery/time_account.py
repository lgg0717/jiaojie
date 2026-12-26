"""Separate real detector updates, shared cross-fit training, and existing readouts. No clock estimates."""
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import csv
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/"runs"
OUT=ROOT/"reports/contour_delivery"
TRACKED={}


def take(p):
    assert p.resolve()==p and p.is_relative_to(ROOT)
    raw=p.read_bytes()
    TRACKED[p.relative_to(ROOT).as_posix()]=hashlib.sha256(raw).hexdigest()
    return raw


def read(p):
    return json.loads(take(p).decode("utf-8-sig"))


def training(ds,group,folder,epochs):
    p=RUNS/folder
    d=read(p/"record.json")
    assert d["status"]=="completed" and d["epochs"]==epochs
    rows=list(csv.DictReader(take(p/"results.csv").decode("utf-8-sig").splitlines()))
    assert len(rows)==epochs and [int(a["epoch"]) for a in rows]==list(range(1,epochs+1))
    times=[float(a["time"]) for a in rows]
    assert all(a>b for a,b in zip(times,[0.]+times[:-1],strict=True))
    assert d["gpu"]=="NVIDIA GeForce RTX 5060 Laptop GPU"
    if "seconds" in d: assert abs(d["seconds"]-times[-1])<.1
    return dict(dataset=ds,group=group,run=folder,epochs=epochs,seconds=times[-1],basis="last_csv_time")


def dependencies(ds):
    facts=[]
    for i in (42,43,44):
        facts.append(training(ds,"original_and_teacher",f"{ds}_r0_s{i}",100))
        if ds=="neu":
            f=RUNS/f"xr_neu_flat_s{i}"
            r=read(f/"record.json")
            assert r["status"]=="completed" and r["readout"]=="flat" and r["source_epochs"]==60
            assert r["epochs"]==r["additional_updates"]==0
            student=r["source"]
            assert student==f"xp_neu_excess_s{i}"
        else: student=f"flat_gc10_recovery_s{i}"
        facts.append(training(ds,"student_trajectory",student,60))
        name=("contour" if ds=="neu" else "contour_gc")+f"_priors/aligned_s{i}"
        p=read(RUNS/name/"receipt.json")
        assert p["kind"]=="aligned" and p["seed"]==i and p["epoch"]==15
        dt=(datetime.fromisoformat(p["finished"])-datetime.fromisoformat(p["started"])).total_seconds()
        assert abs(dt-p.get("seconds",dt))<1.1
        facts.append(dict(dataset=ds,group="axis_model",run=name,epochs=15,
            seconds=p.get("seconds",dt),basis="logged_seconds" if "seconds" in p else "receipt_seconds_resolution"))
    for k in range(3):
        facts.append(training(ds,"shared_out_of_fold",f"cf_{ds}_fold{k}",100))
    if ds=="neu":
        for i in (45,46): facts.append(training(ds,"extra_references",f"{ds}_r0_s{i}",100))
    return facts


def checks(ds):
    facts=[]
    for k in range(3):
        for kind,e in (("inner",100),("student",60)):
            facts.append(training(ds,"nested_"+kind,f"nested_{ds}_{kind}{k}",e))
    for c in ("dense","dense_span","compact"):
        for s in (42,43,44):
            facts.append(training(ds,"matched_"+c,f"matched_{ds}_{c}_s{s}",60))
    return facts


def run(mode):
    rows=[];costs={}
    for ds in ("neu","gc10"):
        a=dependencies(ds)
        if mode!="primary": a+=checks(ds)
        rows.extend(a)
        groups=defaultdict(list)
        for x in a: groups[x["group"]].append(x["seconds"])
        costs[ds]={k:dict(times=v,seconds=sum(v),n=len(v)) for k,v in groups.items()}
        print(ds,{k:round(v["seconds"],2) for k,v in costs[ds].items()})
    assert len({a["run"] for a in rows})==len(rows)
    if mode=="primary": return
    take(Path(__file__))
    payload=dict(rows=rows,costs=costs,inputs=TRACKED,
          excludes=["posthoc_selection","initial_projection","candidate_export","tree_fitting",
                    "evaluation","controls_and_discarded_attempts"])
    f=OUT/"time_account.json"
    if mode=="build" and not f.exists():
        with f.open("x",encoding="utf-8") as stream: json.dump(payload,stream,indent=2,sort_keys=True)
    assert json.loads(f.read_text("utf8"))==payload
    print(len(rows),"distinct records, including six prior-network fits")


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT and sys.argv[1] in ("primary","build","verify")
    run(sys.argv[1])
