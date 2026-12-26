"""Repair-only aggregation for meter_eval after an incorrect GC10 seed loop. No new prediction."""
from scripts.steel_v2 import common as C, meter_eval as M, statistics as ST
from pathlib import Path
import numpy as np
import sys
from scripts.contour.source import dump_records
OUT=C.OUT/"meter"; STORE=C.RUN/"meter"; DS="gc10"; RESULT=OUT/"formal_repair.json"
def run(verify=False):
    lock=C.load(M.LOCK); assert lock["files"]==M.files()
    if verify:assert RESULT.exists()
    ref=C.readgz(M.S.baseline(DS,"r0",42,"best"));names,counts=ST.design(ref)
    out=[]
    for s in C.SEEDS:
        p=STORE/f"s{s}.json.gz"; assert p.exists()
        r=C.readgz(p);assert r["seed"]==s and ST.EF.identity(r)==ST.EF.identity(ref)
        out.append(r)
    readings=[];parts=[];curves=[]
    for r in out:
        a,b=ST.calculate(r,counts);readings.append(a);parts.append(b);curves.append(b)
    y=ST.stack(readings);refs={}
    for arm in ("r0","student"):
        vals=[]
        for s in C.SEEDS:
            vals.append(ST.calculate(C.readgz(M.S.baseline(DS,arm,s,"best")),counts)[0])
        refs[arm]=ST.stack(vals)
    cmp={f"meter_minus_{arm}":ST.compare(y,z,names) for arm,z in refs.items()}
    C.save(RESULT,dict(training_only=True,lock=C.sha(M.LOCK),files=C.hashes([STORE/f"s{s}.json.gz" for s in C.SEEDS]),
        fixed_seed_loop=True,seeds=C.SEEDS,scores={k:y[k][:,0].tolist() for k in ST.KEYS},comparisons=cmp,
        means=ST.means(parts)))
    print("meter repaired",[(k,round(v["value"],4),v["joint95"]) for k,v in cmp["meter_minus_student"].items()],flush=True)
if __name__=="__main__":
    C.guard();run(sys.argv[1:] == ["verify"])
