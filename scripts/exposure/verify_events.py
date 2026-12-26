"""Reconstruct the time measure independently from recorded grid-space matches."""
import numpy as np
from scripts.transverse.verify_events import examine as check_transfer
from scripts.exposure.history import timeline

def reconstruct(data,prefix=None):
    assert tuple(data["update_names"])==("update","first","last","excess","flat","length","quality","thin")
    assert tuple(data["position_names"])==("batch","item","cell","width","height","quality")
    assert tuple(data["stat_names"])==("excess","flat","length","native")
    rows=data['positions'].astype('float64')
    assert np.isfinite(rows).all() and (rows[:,3:5]>0).all() and (rows[:,5]>=0).all()
    a,b=np.minimum(rows[:,3],rows[:,4]),np.maximum(rows[:,3],rows[:,4])
    score=rows[:,5]
    slim=score*(b>=a*4)
    parts=np.column_stack((slim*(b-a)/((b+1)*(a+1)),slim/(b+1),score,slim))
    sums=np.vstack([np.zeros(4),parts.cumsum(axis=0)])
    seen=int(data['seen'])
    n=len(data['batches']) if 'batches' in data else int(data['n_batches'])
    base=seen-n
    def until(x):return sums[np.searchsorted(rows[:,0],x-base)]
    q=data['updates']
    exp=[]
    assert (np.diff(rows[:,0])>=0).all() and np.isfinite(q).all() and q[-1,2]<seen
    for j,(step,first,last,*_) in enumerate(q):
        assert first<=last and last>=base and (not j or step==q[j-1,0]+1 and first==q[j-1,2]+1)
        w=until(last+1)-until(first)
        if j==0 and prefix is not None:w+=prefix
        exp.append([w[0],1.,*w[1:]])
    np.testing.assert_allclose(q[:,3:],exp,rtol=3.e-9,atol=2.e-9)
    np.testing.assert_allclose(data['remainder'],sums[-1]-until(q[-1,2]+1),rtol=3.e-9,atol=2.e-9)
    assert np.array_equal(data['readout'],data['stats'][0])
    e=0.
    for j in range(3):
        weights=np.array(exp)[:,j]
        y=np.average(data["probes"].astype(float),axis=0,weights=weights if weights.sum()>0 else None)
        e=max(e,float(np.max(np.abs(y-data['stats'][j]))))
        np.testing.assert_allclose(y,data['stats'][j],rtol=4.e-6,atol=3.e-6)
    return e

def compare(data,epoch,prev=None):
    res=check_transfer(data,'full')
    n=res['batches']
    assert n*epoch==int(data['seen'])
    pos=data['positions']
    assert np.array_equal(pos[:,:3],data['rows'][:,:3])
    np.testing.assert_allclose(data["rows"][:,5:7],pos[:,3:5]*data["rows"][:,3:4],rtol=0,atol=1e-4)
    a=np.array([[k,i,j] for k,(i,j) in enumerate(timeline(n,epoch),1) if j>=n*(epoch-1)])
    q=data['updates']
    assert np.array_equal(a,q[:,:3])
    err=reconstruct(data,prev)
    res.update(state_error=err,steps=len(q),weight=q[:,3].sum(),equal_fallback=int(q[:,3].sum()==0.))
    return {k:float(v) if isinstance(v,np.floating) else int(v) if isinstance(v,np.integer) else v for k,v in res.items()}

def inspect(path,epoch,arm,record,files):
    f=path/f"coverage/transfer{epoch:03d}.npz"
    g=path/f"shadows/epoch{epoch:03d}.pt"
    prev=None
    if epoch>1:
        with np.load(path/f'coverage/transfer{epoch-1:03d}.npz') as d:prev=d['remainder']
    with np.load(f) as data:
        result=compare(data,epoch,prev)
        if epoch in (1,5,20,50):
            with np.load(path/f"assignment/epoch{epoch:03d}.npz") as z:
                r=z['rows']
                assert np.array_equal(r[:,[0,1,4]],data['positions'][:,[0,1,5]])
                wh=r[:,7:9]+r[:,9:11]
                np.testing.assert_allclose(wh,data['positions'][:,3:5],atol=2.e-5,rtol=2.e-6)
    assert g.exists() and result['batches']==record['batches']
    files.extend([f,g])
    return result
