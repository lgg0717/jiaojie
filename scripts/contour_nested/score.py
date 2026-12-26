"""Fold-stratified, common-source replay. No independent-seed inference from overlapping training folds."""
import numpy as np
from scipy.sparse import csr_matrix
from scripts.bootstrap import N_BOOT, resample_ap
from scripts.metrics import RECALL_GRID, DOMINANT, group_metrics, pool
from scripts.contour_nested import layout as L

RANDOM=20261223
GROUPS=("all","slender","other","horizontal","vertical")


def samples(ds):
    table=L.table(ds)
    key="cluster" if ds=="neu" else "coil"
    names=sorted(table)
    rng=np.random.default_rng(RANDOM)
    sources=[table[n][key] for n in names]
    out=np.zeros((1+N_BOOT,len(sources)),dtype=np.int16)
    owners=set()
    sizes=[]
    for k in range(3):
        ids=np.asarray([i for i,n in enumerate(names) if table[n]["fold"]==k])
        unique,idx=np.unique([sources[i] for i in ids],return_inverse=True)
        assert not owners.intersection(unique)
        owners.update(unique)
        n=len(unique)
        sizes.append(n)
        counts=np.zeros((N_BOOT+1,n),np.int16)
        counts[0]=1
        draws=rng.integers(0,n,(N_BOOT,n))
        np.add.at(counts,(np.arange(1,N_BOOT+1)[:,None],draws),1)
        assert (counts.sum(1)==n).all()
        out[:,ids]=counts[:,idx]
    assert (out[0]==1).all() and sum(sizes)==dict(neu=1293,gc10=433)[ds]
    return names,out,sizes


def one_curve(correct,ids,total,counts):
    # Group ordered false positives into the intervals ending at each TP. This sparse
    # construction is the same as bootstrap.resample_ap but bounds the largest temporary.
    hit=np.flatnonzero(correct)
    if not len(hit): return np.zeros(len(counts))
    upto=hit[-1]+1
    cell=np.searchsorted(hit,np.arange(upto))
    segments=csr_matrix((np.ones(upto,np.float64),(cell,ids[:upto])),shape=(len(hit),counts.shape[1]))
    result=np.zeros(len(counts))
    for j in range(0,len(counts),256):
        sl=slice(j,j+256)
        block=counts[sl]
        copies=block[:,ids[hit]].astype(np.float64)
        tp=copies.cumsum(axis=1)
        pred=(segments@block.T).T.cumsum(axis=1)
        precision=np.divide(tp,pred,out=np.zeros_like(pred),where=copies>0)
        env=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
        stop=np.searchsorted(RECALL_GRID,tp/np.maximum(total[sl,None],1),side="left")
        mass=np.maximum(stop-.5,0)/100
        result[sl]=(env*np.diff(mass,axis=1,prepend=0.)).sum(1)
    check=[0,1,len(counts)//2,len(counts)-1]
    target=resample_ap(correct,ids,total[check],counts[check].astype(np.float64))
    np.testing.assert_allclose(result[check],target,rtol=0,atol=1e-12)
    return result


def operating(g,score,status,gt):
    points={}
    for j in (0,5):
        pred=(score>=.25)&(status[:,j]!=-2)
        tp=int(((status[:,j]>=0)&pred).sum())
        fp=int(pred.sum())-tp
        n=int(gt.sum())
        points[str(50+5*j)]=dict(gt=n,tp=tp,fp=fp,fn=n-tp,recall=100*tp/max(n,1),
            precision=100*tp/max(1,tp+fp),fp_per_image=fp/len(gt))
        if j==0: assert tp==g["tp_at_025"]
    return points


def evaluate(r,counts=None):
    score={};groups={};points={};curves={}
    for key in GROUPS:
        g,mat=group_metrics(r,key)
        groups[key]=g
        score[key]=None if not g["n"] else 100*g["macro_ap" if key=="all" else "weighted_ap"]
        if key not in ("slender","all","other"): continue
        a,ids,cls,conf,hits=pool(r,key)
        points[key]=operating(g,conf,hits,a)
        nc=len(r["names"])
        mask=np.arange(nc)!=r["names"].index(DOMINANT[r["dataset"]])
        weights=(a.sum(0)>0).astype(np.float64) if key=="all" else a.sum(0).astype(np.float64)
        w=mask*weights
        score[key+"_without_dominant"]=float(100*np.average(mat.mean(1),weights=w)) if w.sum() else None
        if key=="slender":
            score["slender75"]=100*g["weighted_ap75"]
            assert abs(score[key+"_without_dominant"]-100*g["without_dominant"])<1e-8
        if counts is None: continue
        totals=counts.astype(np.float64)@a
        ap=np.zeros_like(totals)
        for c in range(nc):
            sel=cls==c
            for col in hits[sel].T:
                keep=col!=-2
                ap[:,c]+=one_curve(col[keep]>=0,ids[sel][keep],totals[:,c],counts)
        ap/=hits.shape[1]
        np.testing.assert_allclose(ap[0],mat.mean(1),rtol=0,atol=1e-10)
        base=(totals>0).astype(np.float64) if key=="all" else totals
        for title,weight in ((key,base),(key+"_without_dominant",base*mask)):
            den=weight.sum(1)
            assert (den>0).all()
            curves[title]=100*(weight*ap).sum(1)/den
            assert abs(curves[title][0]-score[title])<1e-8
    assert groups["slender"]["n"]+groups["other"]["n"]==groups["all"]["n"]
    assert groups["slender"]["n"]==sum(groups[f]["n"] for f in ("vertical","horizontal"))
    return dict(groups=groups,score=score,operating=points),curves


def difference(x,y):
    assert x.keys()==y.keys()
    result={}
    for name in x:
        d=x[name]-y[name]
        assert len(d)==1+N_BOOT and np.isfinite(d).all()
        result[name]=dict(delta=float(d[0]),source95=np.percentile(d[1:],[2.5,97.5]).tolist())
    return result


def test():
    rng=np.random.default_rng(111)
    for cols in (3,100,210):
        draws=rng.multinomial(cols,np.full(cols,1/cols),size=697).astype(np.int16)
        ids=rng.integers(0,cols,800)
        hit=rng.uniform(0,1,len(ids))<.3
        n=draws[:,ids[hit]].sum(1)+rng.integers(0,50,len(draws))
        a=one_curve(hit,ids,n,draws)
        b=resample_ap(hit,ids,n,draws.astype(np.float64))
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    for ds in L.DATA:
        f,draws,s=samples(ds)
        print(ds,len(f),s,draws.shape,flush=True)


if __name__=="__main__": test()
