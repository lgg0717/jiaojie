"""Measure train-only error sources on exact native detections, independent of fitted refinements."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from scripts.crossfit import screen,samples,folds
from scripts.status import ROOT,digest
from scripts.metrics import match,groups,localization,error_summary


def shape_report():
    labels = samples.annotations(sorted(p.name for p in (folds.BASE/"images/train").glob("*.jpg")))
    result = {}
    for f in labels:
        for i in np.flatnonzero(groups(f)["slender"]):
            t = np.array(f["targets"][i])
            s = int(t[3]>t[4])
            wh = t[3:]
            pad = np.minimum(t[1:3]-.5*wh,200-t[1:3]-.5*wh)
            result.setdefault(int(t[0]),[]).append([wh[s],wh[1-s],pad.min(),pad[s],pad[1-s]])
    def summarize(x):
        x = np.array(x)
        return dict(count=len(x),short_median=float(np.median(x[:,0])),long_median=float(np.median(x[:,1])),
                    any_contact=int((x[:,2]<=2.00001).sum()),short_contact=int((x[:,3]<=2.00001).sum()),
                    long_contact=int((x[:,4]<=2.00001).sum()))
    return {str(k):summarize(v) for k,v in result.items()}


def summarize(records):
    if not records: return dict(n=0)
    a = np.array(records)
    names = ["confidence","iou","center_short","center_long","width_short","width_long",
             "short_bias","long_bias","outside_short","outside_long","dfl_short","dfl_long","voter_dispersion"]
    row = dict(n=len(a))
    for name,x in zip(names,a.T,strict=True):
        rho = None if min(len(np.unique(x)),len(np.unique(a[:,1])))<=1 else float(spearmanr(x,a[:,1]).statistic)
        row[name] = dict(mean=x.mean().item(),median=float(np.median(x)),rho_iou=rho)
    return row


def diagnostic():
    sets = {}
    for k in range(3):
        geo,target,native,y = screen.unpack(k,"original")
        r = samples.evaluate(native,y)
        for j,f in enumerate(r["frames"]):
            good = match(f,groups(f)["all"],[.30])[:,0]
            for idx,gt in enumerate(good[:geo["score"].shape[1]]):
                if gt<0 or geo["score"][j,idx]<.25: continue
                t = np.asarray(f["truth"][gt])
                p = np.asarray(f["boxes"][idx])
                den = t[2:]-t[:2]
                s = int(den[0]>den[1])
                l = 1-s
                bias = (p-t).reshape(2,2)
                center = abs(bias.mean(0))/den
                wh = (bias[1]-bias[0])/den
                outside = np.maximum(0,-geo["margin"][j,idx].reshape(2,2)).sum(0)
                dfl = geo["relative"][j,idx].reshape(2,2).mean(0)
                disp = geo["disp"][j,idx].mean()
                vals = [f["scores"][idx],f["ious"][gt][idx],center[s],center[l],abs(wh[s]),abs(wh[l]),
                        wh[s],wh[l],outside[s],outside[l],dfl[s],dfl[l],disp]
                if groups(f)["slender"][gt]:
                    cat = r["names"][int(f["targets"][gt][0])]
                    contact = min(t[l]-16,656-t[2+l]) <= 6.401
                    keys = ["slender",cat,"long_contact" if contact else "long_interior"]
                else:
                    keys = ["other"]
                for key in keys:
                    sets.setdefault(key,[]).append(vals)
    return {key:summarize(z) for key,z in sets.items()}


if __name__=="__main__":
    assert sys.dont_write_bytecode and __debug__ and Path.cwd()==ROOT
    shape = shape_report()
    print(shape,flush=True)
    if len(sys.argv)==1:
        results=diagnostic()
        folds.put(screen.OUT/"geometry.json",dict(train=shape,proposals=results,
                  script=digest(Path(__file__)),features=screen.feature_hashes()))
        for k in ("slender","inclusion","scratches","other"):
            a=results[k]
            print(k,a["n"],[round(a[v]["mean"],4) for v in ("center_short","center_long","width_short","width_long")],
                  [round(a[v]["rho_iou"],3) for v in ("confidence","dfl_short","dfl_long","voter_dispersion")])
    else:
        assert sys.argv[1:]==["labels"]
