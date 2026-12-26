"""Independent CPU reproduction and inspection of the measured training perturbations."""
import numpy as np
from scipy.fft import rfft2,irfft2
import torch
from models.aperture.space import frame,basis,reference
from models.aperture.mix import Track,FIELDS,MODES,COLUMNS
from scripts.aperture.pilot import proposal,unit

def verify():
    result=unit()
    before=torch.get_num_threads()
    assert before>0
    normed=np.random.default_rng(233).normal(size=(32,32))
    x=normed.mean(0)
    x=x[:,None]/np.linalg.norm(x)
    y=np.zeros((32,0))
    q,r=reference(normed,x,y)
    np.testing.assert_allclose(np.sqrt((q*q).mean((1,2))),min(r),atol=1.e-12)
    assert abs(q[0]@x).max()<1.e-12
    return result

def compare(z,mode):
    a,b,c=[z[k].astype(float)*255. for k in FIELDS[:3]]
    assert a.shape==b.shape==c.shape and a.shape[0]==3
    boxes=z["photo_gt"].astype(float)
    x,y=frame(boxes,len(a[0]))
    d=proposal(a.mean(0),b.mean(0))
    controls,r=reference(d,basis(x),basis(y))
    index=("keep","swap","free").index(mode)
    correct=np.clip(a+controls[index][None],0.,255.)
    err=float(abs(correct-c).max())
    assert err<.002,(mode,err)
    r0=z["photo_row"]
    np.testing.assert_array_equal(r0,z["photo"][0])
    np.testing.assert_allclose(r0[9:12],r,rtol=1.e-7,atol=1.e-6)
    assert int(r0[4])==x.shape[1] and int(r0[5])==y.shape[1]
    return err

def replay(z,mode,e,batches,size=16):
    rows=z["photo"]
    assert tuple(z["photo_columns"])==COLUMNS
    assert rows.shape[1]==len(COLUMNS) and np.isfinite(rows).all() and (rows>=0).all()
    assert int(z["photo_batches"])==batches
    if mode=="off" or e>50:
        assert not len(rows) and all(p not in z for p in FIELDS)
        return dict(changed=0,windows=0,error=0.)
    assert len(rows)>0 and all(p in z for p in FIELDS)
    assert (rows[:,0]<batches).all() and (rows[:,1]<size).all() and (rows[:,2]==(rows[:,1]+1)%size).all()
    assert len(np.unique(rows[:,:2],axis=0))==len(rows) and np.equal(rows[:,:8],np.rint(rows[:,:8])).all()
    assert (rows[:,4:6].sum(1)>0).all() and (rows[:,4:6].sum(1)<=rows[:,3]).all()
    assert (rows[:,4:6]>=rows[:,6:8]).all() and rows[:,14].max()<=1.
    np.testing.assert_allclose(rows[:,9:12].min(1),rows[:,12],rtol=1e-10,atol=1e-10)
    assert (rows[:,13]<=rows[:,12]+.002).all() and rows[:,16:18].max()<.002
    if mode=="keep":assert rows[:,15].max()<.002
    err=compare(z,mode)
    return dict(changed=len(rows),windows=int(rows[:,4:6].sum()),error=err,mean_rms=float(rows[:,13].mean()),
                sat=float(rows[:,14].mean()),mean_error=float(rows[:,16].max()),
                max_profile=float(rows[:,15].max()),rms_error=float(rows[:,17].max()))

def check_device(device):
    rng=np.random.default_rng(311)
    pixels=torch.as_tensor(rng.integers(0,256,(5,3,64,64)),device=device,dtype=torch.float32)/255.
    labels=torch.tensor([[.5,.5,.8,.1],[.5,.5,.1,.6],[.5,.5,.1,.6],[.6,.3,.61,.11],[.5,.5,.4,.4]],
                        dtype=torch.float32,device=device)
    ids=torch.tensor([0,0,0,1,3],device=device)
    for mode in MODES:
        for epoch in (5,51):
            t=Track(mode,epoch)
            b=t.feed(dict(img=pixels,bboxes=labels,batch_idx=ids))
            tr=t.close()
            replay(tr,mode,epoch,1,len(pixels))
            assert torch.equal(pixels[2:],b["img"][2:])
            if t.enabled:
                assert not torch.equal(pixels[:2],b["img"][:2])
            else:assert torch.equal(pixels,b["img"])
        t=Track(mode,1)
        empty=t.feed(dict(img=pixels,bboxes=labels[:0],batch_idx=ids[:0]))
        assert not t.example and not t.rows and torch.equal(pixels,empty["img"])
