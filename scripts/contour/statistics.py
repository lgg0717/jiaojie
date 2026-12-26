"""Secondary summaries. No per-class score or leave-one diagnostic is a selection rule."""
from collections import defaultdict
from pathlib import Path
import sys
import json
import numpy as np
from scripts.contour import evaluate as ev
from scripts.status import ROOT,RUNS,read_json,digest
from scripts.sensitivity import joint
from scripts.metrics import groups,match,common_errors
from scripts.crossfit.folds import put


def mean(rows):
    vals=[a for a in rows if a is not None]
    return float(np.mean(vals)) if vals else None


def secondary(records):
    names=records[0]["names"]
    groups_all=[x["groups"] for x in records]
    out={}
    for group in ("all","slender","other","horizontal","vertical"):
        group_rows=[g[group] for g in groups_all]
        assert len(set(g["n"] for g in group_rows))==1
        row=dict(n=group_rows[0]["n"])
        for key in ("macro_ap","weighted_ap","weighted_ap50","weighted_ap75","without_dominant"):
            if key in group_rows[0]:
                v=mean([g[key] for g in group_rows])
                row[key]=None if v is None else 100*v
        row["classes"]={}
        for name in names:
            c=[g["classes"][name] for g in group_rows]
            assert len(set(y["n"] for y in c))==1
            values=dict(n=c[0]["n"])
            for key in ("ap","ap50","ap75","r50"):
                val=mean([item.get(key) for item in c])
                values[key]=100*val if val is not None else None
            row["classes"][name]=values
        out[group]=row
    return out


def load_arm(folder,role):
    details,_=ev.read(folder)
    cases=[a for a in details["records"] if a["role"]==role]
    rows=[read_json(ev.folder_for(folder,x)/"metrics.json") for x in cases]
    ref=read_json(RUNS/"neu_r0_s42"/"record.json")
    names=ev.source_spec(42)[1]["names"]
    return [dict(r,names=names) for r in rows]


def reference(role):
    names=ev.source_spec(42)[1]["names"]
    return [dict(read_json(RUNS/f"neu_r0_s{s}"/joint.FOLDER[role]/"metrics.json"),names=names) for s in joint.FIVE]


def classes(folder):
    by_role={}
    for role in ev.ROLES:
        base=secondary(reference(role))
        group=secondary(load_arm(folder,role))
        by_role[role]=dict(baseline=base,candidate=group)
    put(folder/"secondary.json",by_role)
    return by_role


def text_difference(val,ref):
    if val is None or ref is None:return "—"
    return f"{val-ref:+.3f}"


def print_results(folder):
    details,_=ev.read(folder)
    print(folder.name,ev.decision.fmt(details))
    summary=classes(folder)
    z=summary["best"]
    for key in ("slender","other","horizontal","vertical"):
        a,b=z["candidate"][key],z["baseline"][key]
        print(key,a["n"],text_difference(a["weighted_ap"],b["weighted_ap"]))
    for name,a in z["candidate"]["all"]["classes"].items():
        b=z["baseline"]["all"]["classes"][name]
        cs=z["candidate"]["slender"]["classes"][name]
        bs=z["baseline"]["slender"]["classes"][name]
        print(name,a["n"],text_difference(a["ap"],b["ap"]),cs["n"],text_difference(cs["ap"],bs["ap"]))
    print("without scratches",text_difference(z["candidate"]["slender"]["without_dominant"],
                                               z["baseline"]["slender"]["without_dominant"]))


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    for folder in sys.argv[1:]: print_results((ROOT/"reports"/folder).resolve())
