"""Keep recorded training durations separate from new work, screening and real-time performance."""
from scripts.steel_v2 import common as C
from pathlib import Path
import csv,sys,numpy as np

def inspect(ds,name,epochs):
    p=C.R/name
    f=p/"record.json";a=C.load(f);t=p/"results.csv"
    assert a["status"]=="completed" and a["epochs"]==epochs
    with t.open("r",encoding="utf-8-sig",newline="") as fp:
        table=[{k.strip():v for k,v in x.items()} for x in csv.DictReader(fp)]
    assert [int(r["epoch"]) for r in table]==list(range(1,epochs+1))
    sec=np.asarray([float(r["time"]) for r in table])
    assert np.isfinite(sec).all() and (np.diff(sec)>=0).all() and sec[-1]>0
    if a.get("seconds") is not None:assert abs(a["seconds"]-sec[-1])<.1
    weights={}
    for k in ("best","last"):
        j=p/f"weights/{k}.pt"
        if not j.exists():continue
        weights[k]=C.sha(j)
        if k+"_sha256" in a:assert a[k+"_sha256"]==weights[k]
        elif k in a and type(a[k])==str and len(a[k])==64:assert a[k]==weights[k]
    return dict(name=name,epochs=epochs,seconds=float(sec[-1]),weights=weights,files=C.hashes([t,f]))
def build(ds):
    assert ds in C.NAMES
    pools=dict(teacher=[],recovery=[],holdout_teacher=[],holdout_students=[],inner=[],extra_reference=[])
    links=[]
    for s in C.SEEDS:
        pools["teacher"].append(inspect(ds,f"{ds}_r0_s{s}",100))
        if ds=="neu":
            p=C.R/f"xr_neu_flat_s{s}"
            a=C.load(p/"record.json")
            assert a["status"]=="completed" and a["epochs"]==0 and a["additional_updates"]==0 and a["source_epochs"]==60
            name=a["source"]
            assert name==f"xp_neu_excess_s{s}"
            files=[p/"record.json"]
            for k in ("best","last"):
                weight=p/"weights"/f"{k}.pt";assert a[k+"_sha256"]==C.sha(weight);files.append(weight)
            links.append(dict(readout=p.name,trajectory=name,selection=a["selection"],additional_updates=0,files=C.hashes(files)))
        else:
            name=f"flat_gc10_recovery_s{s}"
        pools["recovery"].append(inspect(ds,name,60))
    if ds=="neu":
        for s in (45,46):pools["extra_reference"].append(inspect(ds,f"{ds}_r0_s{s}",100))
    for k in range(3):
        pools["holdout_teacher"].append(inspect(ds,f"cf_{ds}_fold{k}",100))
        pools["holdout_students"].append(inspect(ds,f"nested_{ds}_student{k}",60))
        pools["inner"].append(inspect(ds,f"nested_{ds}_inner{k}",100))
    total={k:sum(r["seconds"] for r in v) for k,v in pools.items()}
    minimum=sum(total[k] for k in ("teacher","recovery","holdout_teacher","holdout_students"))
    doc=dict(dataset=ds,shared_detection_trajectories=True,recorded_training_only=True,
             model_seconds=total,seconds_for_three_and_shared_folds=minimum,
             inner_screen_seconds=total["inner"],comparison_only_seconds=total["extra_reference"],
             links=links,pools=pools,files=C.hashes([Path(__file__),Path(C.__file__)]))
    C.save(C.ROOT/f"reports/steel_v3/benchmark/{ds}/training_time.json",doc)
    print(ds,total,minimum)
if __name__=="__main__":C.guard();build(sys.argv[1])
