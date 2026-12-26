"""Geometric and distributional error audit. Observe held-out NEU training inputs only."""
from scripts.steel_v2 import common as C
import numpy as np
from scripts.metrics import groups,match
from scipy.stats import spearmanr
from pathlib import Path
from collections import Counter

def summary(rows):
    result=dict(n=len(rows))
    for key in rows[0]:
        vals=np.asarray([r[key] for r in rows],dtype=np.float64)
        if key in ("level","class_id"):result[key]=dict(Counter(map(int,vals)))
        else: result[key]=[vals.mean(),*np.percentile(vals,[10,50,90])]
    result["spearman"]={p:float(spearmanr([r[p] for r in rows],[r["iou"] for r in rows]).statistic)
        for p in ("p","sdrel","excessrel","width","ratio","sx","lx","count","edge","var","drift")}
    return result

def inspect():
    info=[];inputs=[];stats=[]
    for k in range(3):
        names,o,archive=C.training_obs("neu",k,"student",keys=("native","count","window","dfl","ids","boxes","stride","scores"))
        inputs.append(archive)
        y=C.labels("neu",names)
        for t,(f,a,n) in enumerate(zip(y,o["native"],o["count"])):
            gt=np.array(f["truth"],np.float32);cls=np.array(f["targets"])[:,0]
            slim=groups(f)["slender"]
            w=gt[:,2:]-gt[:,:2];center=(gt[:,2:]+gt[:,:2])*.5
            for i in range(len(gt)):
                u=w[i].argmin();v=1-u
                margin=np.minimum(gt[i,:2]-16,656-gt[i,2:])/3.2
                stats.append(dict(slim=bool(slim[i]),width=w[i,u]/3.2,long=w[i,v]/3.2,near_edge=margin[v]<=2.01,
                                  near_flank=margin[u]<=2.01,edge_end=margin[v]<=.01,ratio=w[i,v]/w[i,u],class_id=cls[i]))
            b=a[:min(24,n)]
            slots=np.arange(len(b))+128
            np.testing.assert_array_equal(b[:,:4],o["boxes"][t,slots])
            h=match(dict(f,scores=b[:,4],classes=b[:,5],ious=C.iou(gt,b[:,:4])),np.ones(len(gt),bool),[.30])[:,0]
            for j in np.flatnonzero(h>=0):
                i=h[j]; box=b[j,:4];wh=box[2:]-box[:2]
                u=w[i].argmin();v=1-u
                errors=(box-gt[i]).reshape(2,2)
                bias=np.abs(errors.mean(0))/w[i]; span=(wh-w[i])/w[i];absedge=np.abs(errors).sum(0)/w[i]
                stride=o["stride"][t,128+j]
                d=o["dfl"][t,128+j].astype(float)
                m=d@np.arange(16);var=(d@np.arange(16)**2-m*m).clip(0)
                frac=m%1.;excess=(var-frac*(1-frac)).clip(0)
                sr=(np.sqrt(var)*stride).reshape(2,2).sum(0)/wh
                er=(np.sqrt(excess)*stride).reshape(2,2).sum(0)/wh
                iou=C.iou([gt[i]],[box])[0,0];clip=C.iou([gt[i]],[box.clip(16,656)])[0,0]
                raw=o["boxes"][t,:128];ps=o["scores"][t,:128,int(b[j,5])]
                keep=(C.iou([box],raw)[0]>=.5)&(ps>=.05*b[j,4])
                if keep.any():
                    sub=raw[keep];ave=np.average(sub,axis=0,weights=ps[keep])
                else: sub=box[None];ave=box
                dev=(np.std(sub,axis=0).reshape(2,2).sum(0)/wh)
                movement=(np.abs(ave-box).reshape(2,2).sum(0)/wh)
                gain=C.iou([gt[i]],[ave])[0,0]-iou
                adj=[]
                for axis in (u,v):
                    z=box.reshape(2,2).copy();z[:,axis]=gt[i].reshape(2,2)[:,axis]
                    adj.append(C.iou([gt[i]],[z.ravel()])[0,0]-iou)
                info.append(dict(slim=bool(slim[i]),width=wh[u]/3.2,ratio=wh[v]/wh[u],class_id=int(cls[i]),level=stride,
                    p=b[j,4],edge=min(box[v]-16,656-box[v+2])/3.2,iou=iou,clipping=clip-iou,short_center=bias[u],
                    long_center=bias[v],short_signed=span[u],long_signed=span[v],short_abs=abs(span[u]),long_abs=abs(span[v]),
                    short_oracle=adj[0],long_oracle=adj[1],sx=absedge[u],lx=absedge[v],sdrel=sr[u]+sr[v],
                    excessrel=er[u]+er[v],count=len(sub),var=dev.sum(),drift=movement.sum(),voting_gain=gain))
    result=dict(train=True,inputs=C.hashes([*inputs,Path(__file__),C.FOLDS["neu"]]),gt={},matched={})
    for name,fn in dict(slender=lambda r:r["slim"],other=lambda r:not r["slim"],
            slender_residual=lambda r:r["slim"] and r["class_id"]!=5,
            scratches_slender=lambda r:r["slim"] and r["class_id"]==5).items():
        rows=[r for r in stats if fn(r)]
        result["gt"][name]=dict(n=len(rows),**{f:sum(int(r[f]) for r in rows) for f in ("near_edge","near_flank","edge_end")},
                    short_percentiles=np.percentile([r["width"] for r in rows],[10,50,90]))
        result["matched"][name]=q=summary([r for r in info if fn(r)])
        print(name,result["gt"][name],q["n"],q["level"])
        print({x:round(q[x][0],4) for x in ("iou","clipping","short_abs","long_abs","short_oracle","long_oracle","voting_gain")})
        print({x:round(y,3) for x,y in q["spearman"].items()})
    C.save(C.ROOT/"reports/steel_v3/neu_geometry.json",result)

if __name__=="__main__":
    C.guard();inspect()
