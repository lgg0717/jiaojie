"""Training-only diagnostic tables. Preserve the control rows and fold-level readings."""
import csv
import io
from pathlib import Path
from scripts.crossfit.folds import OUT,put
from scripts.status import read_json,digest

REPORT=OUT/"diagnostics"
SOURCE={"screen":"scores","fusion":"results","axis_screen":"results","transverse":"results"}
KEYS=("slender","all","slender50","slender75","other_slender")


def read():
    entries=[]
    reference=None
    for name,key in SOURCE.items():
        run=read_json(REPORT/f"{name}.json")
        data=run[key]
        if reference is None:reference=data["native"]
        assert all(data["native"][k]==reference[k] for k in ("pooled","folds"))
        for arm,d in data.items():
            if arm=="native" and name!="screen":continue
            out=dict(family=name,arm=arm)
            for k in KEYS:
                out[k]=d["pooled"][k]
                out[k+"_delta"]=d["pooled"][k]-reference["pooled"][k]
                for fold in ("0","1","2"):
                    out[f"fold{fold}_{k}_delta"]=d["folds"][fold][k]-reference["folds"][fold][k]
            out["common"]=d["loc"]["candidate"]["matched"]
            out["gained"]=d["loc"]["gained"]
            out["lost"]=d["loc"]["lost"]
            for k in ("iou","short_center","short_length","long_center","long_length"):
                out[k+"_delta"]=d["loc"]["candidate"][k]["mean"]-d["loc"]["reference"][k]["mean"]
            for c,v in d["pooled"]["classes"]["slender"].items():
                a=v["ap"]
                out["slender_"+c+"_delta"]=None if a is None else 100*(a-reference["pooled"]["classes"]["slender"][c]["ap"])
            entries.append(out)
    return entries


def write():
    entries=read()
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=entries[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)
    dest=REPORT/"pooled.csv"
    raw=buf.getvalue().encode("utf-8-sig")
    if dest.exists():assert dest.read_bytes()==raw
    else:
        with dest.open("xb") as f: f.write(raw)
    put(REPORT/"pooled.json",dict(inputs={n:digest(REPORT/f"{n}.json") for n in SOURCE},
          script=digest(Path(__file__)),csv=digest(dest),entries=entries))
    for z in entries:
        print(f"{z['family']:12} {z['arm']:27}",*(f"{z[k]:+.3f}" for k in
              ("slender_delta","all_delta","other_slender_delta","fold0_slender_delta","fold1_slender_delta","fold2_slender_delta")))


if __name__=="__main__":
    write()
