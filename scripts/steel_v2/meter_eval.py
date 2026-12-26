"""Training-locked alarm-budget readout applied to the fixed compact students."""
from scripts.steel_v2 import common as C, meter_fit as M, alarms as A, statistics as ST, study as S
from models.steel_v2 import native as N, meter as B
from pathlib import Path
import numpy as np, sys, hashlib
from scripts.contour.source import dump_records

DS="gc10"
OUT=C.OUT/"meter"
STORE=C.RUN/"meter"
LOCK=OUT/"formal_lock.json"
RESULT=OUT/"formal.json"
GAIN=1.0

def files():
    base=[Path(__file__),Path(B.__file__),Path(M.__file__),Path(A.__file__),Path(ST.__file__),
          C.OUT/"报警预算预设.md",C.OUT/"研究约定.md",C.OUT/"命中质量联合监督.md",
          C.OUT/"fit/lock.json",C.RUN/"fit/gc10/full/fit.json",C.RUN/"fit/gc10/full/hit.npz",
          C.OUT/"meter/screen_lock.json",C.OUT/"meter/screen.json",C.OUT/"alarms/gc10.json",
          C.FOLDS[DS],C.ROOT/"scripts/metrics.py",C.ROOT/"scripts/contour/metrics.py",
          C.ROOT/"scripts/sensitivity/joint.py",C.ROOT/"scripts/bootstrap.py"]
    for s in C.SEEDS:
        base.extend([S.file(DS,"flat","best","student",s)])
    return C.hashes(base)

def training_spec():
    labels=[];raw=[];cal=[]
    tree=M.C # no-op to retain fixed module provenance
    with np.load(C.RUN/"fit/gc10/full/hit.npz",allow_pickle=False) as a:
        kernel=N.Kernel(dict(a))
    for k in range(3):
        names,obs,p=C.training_obs(DS,k,"teacher")
        labels.extend(C.labels(DS,names))
        rows=[v[:m].copy() for v,m in zip(obs["native"],obs["count"],strict=True)]
        raw.extend(rows)
        cal.extend(kernel.process(x,C.WINDOW[DS],1,.5) for x in rows)
    definition=M.estimate(labels,raw,cal)
    spec=definition["spec"].copy()
    spec["gain"]=GAIN
    return spec,definition

def lock():
    assert not LOCK.exists() and not RESULT.exists()
    spec,definition=training_spec()
    C.lock(LOCK,[C.ROOT/p for p in files()],dataset=DS,training_only=True,source="crossfit teacher candidates",
           gain=GAIN,formula="class rarity plus local overlap attenuation",spec=spec,fit=definition,
           roles=["student"],seeds=C.SEEDS,threshold=.25)

def checked():
    z=C.load(LOCK)
    assert z["files"]==files() and z["gain"]==GAIN and z["training_only"]
    return z

def evaluate(verify=False):
    checked()
    if verify:assert RESULT.exists()
    ref=C.readgz(S.baseline(DS,"r0",42,"best"))
    names,counts=ST.design(ref)
    labels=[dict(f) for f in ref["frames"]]
    spec=C.load(LOCK)["spec"]
    rows=[]; used=[]
    for s in C.SEEDS:
        source=S.file(DS,"flat","best","student",s)
        x=C.readgz(source)
        assert ST.EF.identity(x)==ST.EF.identity(ref)
        a=S.as_rows(x)
        out=[]
        with np.load(C.RUN/"fit/gc10/full/hit.npz",allow_pickle=False) as z:
            kernel=N.Kernel(dict(z))
        for q in a:out.append(B.change(kernel.process(q,C.WINDOW[DS],1,.5),spec))
        rid=hashlib.sha256(f"{C.sha(LOCK)}:{s}".encode()).hexdigest()
        r=S.from_rows(x,out,rid,f"steel2_gc10_meter_s{s}_best",x["sha256"])
        p=STORE/f"s{s}.json.gz";p.parent.mkdir(parents=True,exist_ok=True);dump_records(p,r)
        rows.append(r);used.append(p)
    readings=[];curves=[]
    for r in rows:
        a,b=ST.calculate(r,counts);readings.append(a);curves.append(b)
    y=ST.stack(readings)
    # Fixed references are existing records. The new candidate is not used to select any weight.
    refs={}
    for arm in ("r0","student"):
        rr=[]
        for s in (ST.joint.FIVE if arm=="r0" else C.SEEDS):
            rr.append(ST.calculate(C.readgz(S.baseline(DS,arm,s,"best")),counts)[0])
        refs[arm]=ST.stack(rr)
    cmp={f"meter_minus_{arm}":ST.compare(y,z,names) for arm,z in refs.items()}
    pooled=ST.means([{"groups":x["groups"],"operating":x["operating"]} for x in readings])
    C.save(RESULT,dict(training_only=True,lock=C.sha(LOCK),files=C.hashes(used),spec=spec,
                      seeds=C.SEEDS,individual=[x["groups"] for x in readings],mean=pooled,
                      scores={k:y[k][:,0].tolist() for k in ST.KEYS},comparisons=cmp))
    print("meter formal",[(k,round(v["value"],4),v["joint95"]) for k,v in cmp["meter_minus_student"].items()],flush=True)

if __name__=="__main__":
    C.guard()
    action=sys.argv[1]
    if action=="lock":lock()
    else:
        assert action in ("run","verify")
        evaluate(action=="verify")
