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


def examine(data,mode):
    assert tuple(data["columns"])==COLUMNS and tuple(data["batch_columns"])==BATCH
    r=data["rows"].astype(float)
    batches=data["batches"].astype(float)
    assert r.shape[1]==len(COLUMNS) and batches.shape[1]==len(BATCH)
    assert np.isfinite(r).all() and np.isfinite(batches).all() and np.isfinite(data["patch"]).all()
    assert (data["selected"]==r).all(1).sum()==1
    assert r[:,0].min()>=0 and r[:,0].max()<len(batches) and (np.diff(r[:,0])>=0).all()
    assert (r[:,1]>=0).all() and (r[:,1]<16).all() and (r[:,2]>=0).all() and (r[:,2]<8400).all()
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


def inspect(path,epoch,arm,record,files):
    f=path/f"coverage/transfer{epoch:03d}.npz"
    with np.load(f,allow_pickle=False) as z:
        result=examine(z,arm["objective"])
    assert result["batches"]==record["batches"]
    files.append(f)
    return result
