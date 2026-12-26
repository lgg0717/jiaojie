"""Build read-only study tables from locked measurement receipts. No model evaluation."""
from scripts.steel_v2 import common as C
import sys,io,csv,numpy as np
from pathlib import Path

def save_csv(path,rows):
    assert rows
    w=io.StringIO(newline="")
    assert all(set(r)==set(rows[0]) for r in rows)
    writer=csv.DictWriter(w,fieldnames=list(rows[0].keys()),lineterminator="\n")
    writer.writeheader();writer.writerows(rows)
    b=w.getvalue().encode("utf-8-sig")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:f.write(b)
    assert path.read_bytes()==b,path

def operating(ds,study,d):
    sup=d/"supplement.json"
    q=C.load(sup);assert q["dataset"]==ds and q["development_only"]
    C.check(q["files"])
    tab=d/"tables"
    op=[];ar=[];mac=[];geo=[]
    for arm,m in q["arms"].items():
        want=("42","43","44","45","46") if ds=="neu" and arm=="r0" else ("42","43","44")
        assert tuple(m)==want
        for seed,z in m.items():
            common=dict(dataset=ds,role="best",method=arm,seed=seed)
            mac.append(dict(**common,macro_no_major=z["no_major_macro"]))
            for t,points in z["operating"].items():
                for mode,p in points.items():
                    assert p["fp"]==p["fp_thin"]+p["fp_other"]
                    for key,u in p["groups"].items():
                        op.append(dict(**common,iou=t,rule=mode,group=key,truth=u["n"],tp=u["tp"],
                            recall=u["recall"],global_fp=p["fp"],global_fp_per_image=p["fp_per_image"],
                            global_fp_thin=p["fp_thin"],global_fp_other=p["fp_other"],total_outputs=p["included"]))
            for rule,groups in z["sensitivity"].items():
                for group,a in groups.items():
                    ar.append(dict(**common,assignment=rule[:-1],cutoff=rule[-1],group=group,
                           n=a["n"],AP50_95=a["ap"]))
    for arm,v in q["compared"].items():
        for seed,groups in v.items():
            for group,p in groups.items():
                for side in ("reference","candidate"):
                    a=p[side];g=a["mean_geometry"] or {}
                    geo.append(dict(dataset=ds,role="best",method=q["focus"],vs=arm,seed=seed,group=group,
                        side=side,common=p["common"],matched30=a["matched_30"],hit50=a["hit_50"],hit75=a["hit_75"],
                        max50=a["permissive_stored_50"],max75=a["permissive_stored_75"],
                        iou=g.get("iou"),short_center=g.get("short_center"),short_span=g.get("short_span"),
                        long_center=g.get("long_center"),long_span=g.get("long_span")))
    for name,items in (("working_points",op),("aspect",ar),("no_major_macro",mac),("geometry",geo)):
        save_csv(tab/(name+".csv"),items)
    return [sup]
def formal(ds,study,d):
    paths=[d/"formal.json"]
    doc=C.load(paths[0]);C.check(doc["files"])
    assert doc["dataset"]==ds and doc["development_only"]
    diffs=[];classes=[];groups=[];runs=[]
    for role in ("best","last"):
        p=d/(role+".json");paths.append(p)
        a=C.load(p);C.check(a["files"])
        assert a["dataset"]==ds and a["role"]==role and a["development"] and a["lock"]==doc["lock"]
        for k,desc in a["comparisons"].items():
            for metric,z in desc.items():
                diffs.append(dict(dataset=ds,role=role,focus=a["focus"],against=k,metric=metric,
                    focus_mean=z["candidate"],reference_mean=z["reference"],difference=z["value"],
                    joint_low=z["joint95"][0],joint_high=z["joint95"][1],
                    source_low=z["source95"][0],source_high=z["source95"][1],
                    seed_low=z["seed95"][0],seed_high=z["seed95"][1],
                    leave_one_source_min=z["drop_source_range"][0],leave_one_source_max=z["drop_source_range"][1],
                    min_leave_one_fit=min(z["drop_seed"]+z["drop_reference_seed"]),n_valid=z["valid_draws"]))
        for k,desc in a["reads"].items():
            for i,s in enumerate(desc["seeds"]):
                m=desc["individual"][i]["groups"]
                runs.append(dict(dataset=ds,role=role,method=k,seed=s,native=desc["native_ap"][i],
                       all=100*m["all"]["macro_ap"],slender=100*m["slender"]["weighted_ap"],
                       residual=100*m["slender"]["without_dominant"],other=100*m["other"]["weighted_ap"]))
            for g,v in desc["mean"]["groups"].items():
                common=dict(dataset=ds,role=role,method=k,n_seeds=len(desc["seeds"]),group=g)
                groups.append(dict(**common,n=v["n"],macro=v.get("macro_ap"),weighted=v.get("weighted_ap"),
                    residual_weighted=v.get("without_dominant"),weighted75=v.get("weighted_ap75"),
                    weighted50=v.get("weighted_ap50"),recall50=v.get("r50")))
                for name,z in v["classes"].items():
                    classes.append(dict(**common,class_name=name,n=z["n"],ap=z["ap"]))
    for name,rows in (("differences",diffs),("classes",classes),("groups",groups),("runs",runs)):
        save_csv(d/"tables"/(name+".csv"),rows)
    return paths
def build(ds,study):
    assert ds in C.NAMES and study.replace("_","").isalnum()
    d=C.ROOT/"reports/steel_v3"/study/ds
    paths=[Path(__file__),Path(C.__file__)]
    if study!="benchmark":paths.extend(formal(ds,study,d))
    paths.extend(operating(ds,study,d))
    outputs=sorted((d/"tables").glob("*.csv"))
    C.save(d/"tables"/"receipts.json",dict(source=C.hashes(paths),generated=C.hashes(outputs)))
    print(ds,study,len(outputs),flush=True)
if __name__=="__main__":C.guard();build(*sys.argv[1:])
