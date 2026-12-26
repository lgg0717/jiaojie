"""Quantify opportunities and counterexamples on NEU training data before fitting."""
from scripts.steel_v2 import common as C
from scripts.metrics import groups
from pathlib import Path
import numpy as np

OUT=C.ROOT/"reports/steel_v3/gain"
def cut(b,win):
    return np.clip(b,np.tile(win[:2],2),np.tile(win[2:],2))
def axis_bound(b,g,ax,win):
    c=b.copy()
    ids=[ax,ax+2]
    d=g[ids]-b[ids]
    span=b[ax+2]-b[ax]
    if span<1:return 0.,0.
    c[ids]=b[ids]+span*np.round(np.clip(d/span,-.20,.20)/.04)*.04
    return float(C.iou(g,cut(c,win))[0,0]),np.abs(d/span).mean()
def main():
    C.guard();ds="neu";advances=[];deps=[Path(__file__),C.FOLDS[ds],Path(C.__file__)]
    tallies=np.zeros((3,6),int)
    w=np.array(C.WINDOW[ds],float)
    for k in range(3):
        ns,o,p=C.training_obs(ds,k,"student",keys=("native","count","window","boxes","scores"))
        deps.extend([p,p.parent/"receipt.json"])
        for i,ann in enumerate(C.labels(ds,ns)):
            boxes=o["boxes"][i,:64];scores=o["scores"][i,:64]
            native=o["native"][i,:o["count"][i]]
            for g,thin,t in zip(ann["truth"],groups(ann)["slender"],ann["targets"],strict=True):
                g=np.array(g,dtype=float);cls=int(t[0])
                ok=(C.iou(g,boxes)[0]>=.50)&(scores[:,cls]>.001)
                op=ok&(scores[:,cls]>=.25)
                h=1+int(cls!=5) if thin else 0
                match=np.flatnonzero((native[:,5]==cls)&(C.iou(g,native[:,:4])[0]>=.30)&(native[:,4]>=.008))
                tallies[h]+=[1,ok[:16].any(),ok[:32].any(),ok.any(),op.any(),len(match)>0]
                if not len(match):continue
                xy=native[match[0],:4].astype(float);b=cut(xy,w)
                wh=b[2:]-b[:2];a=int(wh.argmin())
                if wh.min()<1:continue
                before=C.iou(g,xy)[0,0];j=C.iou(g,b)[0,0]
                short,se=axis_bound(b,g,a,w);long,le=axis_bound(b,g,1-a,w)
                adj=np.abs(g-b)/np.tile(wh,2)
                thin_errors=adj[[a,a+2]]
                advances.append([h,before,j,max(j,short),max(j,long),se,le,wh.max()/wh.min(),
                    *(thin_errors<.04),*(thin_errors>.20)])
    rows=np.array(advances,float)
    out={}
    for tag,sel in {"other":[0],"scratch":[1],"slender_except_scratch":[2],"slender":[1,2]}.items():
        a=rows[np.isin(rows[:,0],sel)]
        counts=tallies[sel].sum(0)
        out[tag]=dict(truth=counts[0],proposal50=counts[1:4],proposal50_at25=counts[4],
          matched30_at008=counts[5],n=len(a),iou_original_clip_short_long=a[:,1:5].mean(0),
          error_short_long=a[:,5:7].mean(0),observed_aspect_q10_50_90=np.quantile(a[:,7],[.1,.5,.9]),
          fraction_near_edge=a[:,8:10].mean(),fraction_large=a[:,10:12].mean(),
          gain_atleast04=((a[:,3:5]-a[:,2:3])>=.04).mean(0),cross75=(a[:,1:5]>=.75).sum(0))
    C.save(OUT/"training_diagnosis.json",dict(only_training=True,unfitted=True,table=out,files=C.hashes(deps)))
    print(C.dumps(out))
if __name__=="__main__":main()
