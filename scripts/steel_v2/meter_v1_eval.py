"""Apply the fixed training-locked alarm meter to the archived first-version readout."""
from scripts.steel_v2 import common as C, meter_eval as M, statistics as ST
from models.steel_v2 import meter as B
from pathlib import Path
import numpy as np,sys,hashlib
from scripts.contour.source import dump_records
DS="gc10";OUT=C.OUT/"meter";STORE=C.RUN/"meter_v1";LOCK=OUT/"v1_lock.json";RESULT=OUT/"v1.json"
def files():
 p=[Path(__file__),Path(B.__file__),M.LOCK,C.OUT/"meter/formal_lock.json",
    C.OUT/"报警预算结果.md",C.OUT/"研究约定.md",C.ROOT/"scripts/metrics.py",C.ROOT/"scripts/sensitivity/joint.py"]
 for s in C.SEEDS:p.append(M.S.baseline(DS,"v1",s,"best"))
 return C.hashes(p)
def lock():
 assert not LOCK.exists() and not RESULT.exists()
 C.lock(LOCK,[C.ROOT/p for p in files()],dataset=DS,training_only=True,gain=1.,source="fixed first-version readout")
def run(verify=False):
 z=C.load(LOCK);assert z["files"]==files()
 if verify:assert RESULT.exists()
 ref=C.readgz(M.S.baseline(DS,"r0",42,"best"));names,counts=ST.design(ref)
 spec=C.load(M.LOCK)["spec"];records=[];used=[]
 for s in C.SEEDS:
  x=C.readgz(M.S.baseline(DS,"v1",s,"best"));a=M.S.as_rows(x)
  out=[B.change(q,spec) for q in a]
  rid=hashlib.sha256(f"{C.sha(LOCK)}:{s}".encode()).hexdigest()
  r=M.S.from_rows(x,out,rid,f"steel2_gc10_meter_v1_s{s}_best",x["sha256"])
  p=STORE/f"s{s}.json.gz";p.parent.mkdir(parents=True,exist_ok=True);dump_records(p,r);records.append(r);used.append(p)
 vals=[];parts=[]
 for r in records:
  a,b=ST.calculate(r,counts);vals.append(a);parts.append(b)
 y=ST.stack(vals)
 refs={}
 for arm in ("r0","v1","student"):
  rr=[]
  for s in C.SEEDS:rr.append(ST.calculate(C.readgz(M.S.baseline(DS,arm,s,"best")),counts)[0])
  refs[arm]=ST.stack(rr)
 cmp={f"meter_minus_{arm}":ST.compare(y,q,names) for arm,q in refs.items()}
 C.save(RESULT,dict(training_only=True,lock=C.sha(LOCK),files=C.hashes(used),scores={k:y[k][:,0].tolist() for k in ST.KEYS},
  comparisons=cmp,means=ST.means(parts)))
 print("meter v1",[(k,round(v["value"],4),v["joint95"]) for k,v in cmp["meter_minus_v1"].items()],flush=True)
if __name__=="__main__":
 C.guard();a=sys.argv[1];lock() if a=="lock" else run(a=="verify")
