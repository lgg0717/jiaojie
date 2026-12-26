"""Independent NumPy replay of the area energies, both orthogonal projections, and loss accounting."""
import numpy as np
from models.transverse.loss import COLUMNS,BATCH


def replay(patch,row):
    _,_,idx,step,*_=row
    size=640//int(step)
    i,j=divmod(int(idx)-{8:0,16:6400,32:8000}[int(step)],size)
    assert 0<=i<size and 0<=j<size and patch.shape==(2,{8:64,16:128,32:256}[int(step)],7,7)
    teacher,student=patch.astype(float)
    totals=np.zeros(4)
    for a in range(1,6):
        for b in range(1,6):
            if not (0<=i+a-3<size and 0<=j+b-3<size):
                continue
            t=teacher[:,a,b]
            d=student[:,a,b]-t
            totals[:2]+=[t@t,d@d]
            for axis in (0,1):
                shift=np.asarray([axis,1-axis])
                left,right=[teacher[:,x,y] for x,y in ((a,b)-shift,(a,b)+shift)]
                vectors=np.column_stack((left-t,right-t))
                # Independent SVD of the two raw coordinate differences, with numerically null directions removed.
                u,w,_=np.linalg.svd(vectors,full_matrices=False)
                threshold=max(1.e-20,t@t+left@left+right@right)*1.e-10
                keep=w*w>threshold*.25
                totals[axis+2]+=np.square(u[:,keep].T@d).sum()
    gap=float(np.max(abs(totals-row[-4:])/np.maximum(1.,np.abs(totals))))
    assert gap<2.e-4,(gap,totals,row[-4:])
    return gap


def ordinary(data,mode):
    assert tuple(data["columns"])==COLUMNS and tuple(data["batch_columns"])==BATCH
    r=data["rows"].astype(float)
    batches=data["batches"].astype(float)
    assert r.shape[1]==len(COLUMNS) and batches.shape[1]==len(BATCH)
    assert np.isfinite(r).all() and np.isfinite(batches).all() and np.isfinite(data["patch"]).all()
    assert (data["selected"]==r).all(1).sum()==1
    assert r[:,0].min()>=0 and r[:,0].max()<len(batches) and (np.diff(r[:,0])>=0).all()
    assert (r[:,1]>=0).all() and (r[:,1]<32).all() and (r[:,2]>=0).all() and (r[:,2]<8400).all()
    assert np.array_equal(r[:,3],np.where(r[:,2]<6400,8,np.where(r[:,2]<8000,16,32)))
    assert (r[:,4]>=0).all() and (r[:,5:7]>0).all() and (r[:,7:]>=0).all()
    assert (r[:,9:]<=r[:,8:9]*1.0001+1.e-5).all()
    w,h=r[:,5],r[:,6]
    short=np.maximum(w,h)>=4*np.minimum(w,h)
    general=r[:,8]/np.maximum(1e-6,r[:,7])
    x,y=(r[:,9:11]/np.maximum(1.e-6,r[:,7:8])).T
    across=np.where(w<h,x,y)
    along=np.where(w<h,y,x)
    group=r[:,0].astype(int)
    tally=lambda v:np.bincount(group,weights=v.astype(float),minlength=len(batches))
    size=tally(np.ones_like(w))
    slim=tally(short)
    assert np.array_equal(batches[:,:2],np.stack([size,slim],1))
    plain=tally(general)/np.maximum(1,size)
    a=tally(across*short)/np.maximum(1,slim)
    b=tally(along*short)/np.maximum(1,slim)
    added={"none":plain*0,"full":plain,"short":plain+a,"along":plain+b}[mode]
    expected=np.column_stack((plain,a,b,added,added+batches[:,2]))
    err=float(abs(expected-batches[:,5:]).max())
    np.testing.assert_allclose(expected,batches[:,5:],rtol=2.e-5,atol=2.e-6)
    assert (batches[:,2:5]>=-1.e-6).all()
    raw=replay(data["patch"],data["selected"])
    return dict(cells=len(r),thin=int(slim.sum()),batches=len(batches),positive_batches=int((slim>0).sum()),
        base=float(batches[:,2].sum()),full=float(batches[:,5].sum()),short=float(batches[:,6].sum()),
        along=float(batches[:,7].sum()),added=float(batches[:,8].sum()),max_error=max(err,raw),patches=1)



from pathlib import Path
from collections import Counter
import math
import hashlib

def examine(data,mode,source_debt=None):
    modes=('restore','random','area')
    assert mode in (*modes,"off")
    e=int(data['epoch']);s=int(data['seed'])
    raw=data['ledger'];added=data['appended'];g=data['geometry']
    files=data['source_names']
    steps=len(raw)
    assert raw.shape==(steps,16,10) and len(files)==steps*16==len(set(files))
    assert len(data['original_hash'])==steps and len(data['replay_hash'])==len(added)
    assert g.shape[1]==8 and added.shape[1]==7
    assert np.isfinite(g).all() and np.isfinite(raw).all()
    assert (g[:,2]>=0).all() and (g[:,3:4]==g[:,3:4].astype(bool)).all()
    assert (g[:,4:6]>=0).all() and (g[:,6:]>0).all() and (g[:,4:6]<=g[:,6:]*1.0002).all()
    q=np.minimum(1,g[:,4:6]/g[:,6:])
    pos=g[:,0].astype(int)*16+g[:,1].astype(int)
    assert len(set(map(tuple,g[:,:3])))==len(g)
    if e>50:assert len(added)==len(g)==0
    hits=(q[:,:,None]>=np.array([.50,.55,.60,.65,.70,.75,.80,.85,.90,.95])).sum(-1)
    amount=np.zeros(len(files),int);area=np.full(len(files),2.);n=np.zeros(len(files),int)
    np.maximum.at(amount,pos,hits[:,1]-hits[:,0])
    ok=(q>0).all(1)
    np.minimum.at(area,pos[ok],q[ok].prod(1))
    np.add.at(n,pos[ok],1)
    before=raw[:,:,3].ravel()
    if source_debt is not None:
        assert np.array_equal(before,[source_debt.get(str(f),0) for f in files])
    if e==1:assert not before.any()
    total=amount+before
    select=total>=10
    assert (before>=0).all() and (before<10).all() and (before==before.astype(int)).all()
    if source_debt is not None:source_debt.update(zip(files.tolist(),(total%10).astype(int)))
    assert np.array_equal(raw[:,:,:6].reshape(-1,6),np.column_stack((amount,area,n,before,select,total%10)))
    assert np.array_equal(raw[:,:,6].ravel(),select)
    for j in range(steps):
        order=[]
        for k in np.nonzero(raw[j,:,2])[0]:
            code=int.from_bytes(hashlib.sha256(('roll-replay-v1/%d/%d/%s'%(s,e,files[j*16+k])).encode()).digest()[:8],'little')
            order.append((int(k),code))
        num=int(select[j*16:j*16+16].sum())
        assert len(order)>=num
        for m,key in enumerate([lambda p:p[1],lambda p:(raw[j,p[0],1],p[1])]):
            expect=sorted(k for k,_ in sorted(order,key=key)[:num])
            assert np.array_equal(raw[j,:,8+m],np.isin(np.arange(16),expect))
    assert not raw[:,:,7].any()
    columns={'restore':6,'off':7,'random':8,'area':9}
    goal=np.zeros_like(raw[:,:,6]) if mode=="off" else raw[:,:,columns[mode]]
    index=np.argwhere(goal)
    assert np.array_equal(index,added[:,:2])
    assert np.array_equal(added[:,2],np.cumsum(goal,1)[goal.astype(bool)]+15)
    assert (added[:,3]>=added[:,4]).all() and (added[:,4]>0).all()
    sizes=16+goal.sum(1)
    r=data['rows']
    assert (r[:,1]<sizes[r[:,0].astype(int)]).all()
    a=data['scales']
    assert a.shape==(len(sizes),2,3) and np.isfinite(a).all()
    b=data['batches'][:,[9,3,4]].astype(float)
    np.testing.assert_allclose(a[:,0,:],b*sizes[:,None],rtol=1e-6,atol=1.e-5)
    np.testing.assert_allclose(a[:,1,:],b*16,rtol=1e-6,atol=1.e-5)
    stats=ordinary(data,'full')
    assert stats['batches']==steps
    return dict(**stats,active=len(added),targets=int(added[:,3].sum()),repeated_slender=int(added[:,4].sum()),
         extra_cells=int((r[:,1]>=16).sum()),observed=len(g),owed=int(amount.sum()),max_batch=int(sizes.max()),
         extra_c2=int(added[:,5].sum()),extra_c5=int(added[:,6].sum()),
         different_random=int((raw[:,:,6]!=raw[:,:,7]).any(1).sum()),different_area=int((raw[:,:,6]!=raw[:,:,8]).any(1).sum()))

def inspect(path,epoch,arm,record,files,debt):
    f=path/f"coverage/transfer{epoch:03d}.npz"
    with np.load(f,allow_pickle=False) as z:
        assert int(z["epoch"])==epoch and int(z["seed"])==int(path.name[-2:])
        assert z["source_names"].tolist()==record["sample_order"] and str(z["dataset"])==path.name.split('_')[1]
        result=examine(z,arm["objective"],debt)
        from models.repay.mean import check_mean
        result.update(check_mean(z))
        if arm["objective"]!="restore":
            a=path.parent/path.name.replace('_'+arm["objective"]+'_','_restore_')/'coverage'/f.name
            with np.load(a,allow_pickle=False) as main:
                for key in ('source_names','ledger','geometry','original_hash'):
                    assert np.array_equal(z[key],main[key])
            files.append(a)
    assert result["batches"]==record["batches"]
    files.append(f)
    return result
