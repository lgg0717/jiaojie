from __future__ import annotations
import gzip, json, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"runs/steel_v3/external/severstal_v1"
ARMS=("r0","student","gain");SEEDS=(42,43,44)

def load(arm,seed):
    p=OUT/"predictions"/f"{arm}_s{seed}.json.gz"
    with gzip.open(p,"rt",encoding="utf8") as f:r=json.load(f)
    assert r["arm"]==arm and r["seed"]==seed and r["limit"]==6666
    for fr in r["frames"]:
        pred=np.asarray(fr["pred"],np.float32).reshape(-1,6)
        assert np.isfinite(pred).all() and (len(pred)==0 or np.all(np.diff(pred[:,4])<=1e-6))
    return r

def paired_ci(a,b,seed=20261225,n=5000):
    d=np.asarray(b,np.float64)-np.asarray(a,np.float64)
    rng=np.random.default_rng(seed);v=np.empty(n,np.float64)
    for i in range(n):v[i]=d[rng.integers(0,len(d),len(d))].mean()
    return [float(d.mean()),float(np.quantile(v,.025)),float(np.quantile(v,.975))]

def main():
    runs={(a,s):load(a,s) for a in ARMS for s in SEEDS}
    table=[]
    for (a,s),r in runs.items():
        table.append(dict(arm=a,seed=s,frames=len(r["frames"]),all_ap=float(r["metrics"]["all"]["ap50_95"]),
                          all_ap50=float(r["metrics"]["all"]["ap50"]),slender_ap=float(r["metrics"]["slender"]["ap50_95"]),
                          slender_ap50=float(r["metrics"]["slender"]["ap50"]),all_gt=int(r["metrics"]["all"]["gt"]),
                          slender_gt=int(r["metrics"]["slender"]["gt"]),
                          all_r25=float(np.mean(r["recall25"]["all"])),slender_r25=float(np.mean(r["recall25"]["slender"]))))
    means={a:{k:float(np.mean([x[k] for x in table if x["arm"]==a])) for k in ("all_ap","all_ap50","slender_ap","slender_ap50","all_r25","slender_r25")} for a in ARMS}
    # Paired fixed-threshold image recall, separately per seed and pooled over seed-image pairs.
    cis={}
    for g in ("all","slender"):
        base=np.concatenate([np.asarray(runs[("r0",s)]["recall25"][g],np.float32) for s in SEEDS])
        for a in ("student","gain"):
            cur=np.concatenate([np.asarray(runs[(a,s)]["recall25"][g],np.float32) for s in SEEDS])
            cis[f"{a}_minus_r0_{g}"]=paired_ci(base,cur,seed=20261225+len(cis))
    out=dict(format="external-report-v1",source="severstal_v1",frames=6666,per_run=table,means=means,paired_recall_ci=cis,
             caveat="positive external images only, class agnostic, no background-only images")
    path=ROOT/"reports/steel_v3/独立外部评估结果.json";path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8",newline="\n") as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
