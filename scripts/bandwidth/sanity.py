"""Independent checks on DFL targets, matched task assignments, bin mean and inverse."""
import numpy as np
import torch
from scripts.bandwidth.dry import span,change,B
from models.bandwidth.codec import KINDS,encode,decode,remap,BandProjection,BandRegression

def inverse(x,h,kind):
    p=change(x,h,kind,True)
    u=p[:,:2]+p[:,2:]
    gap=np.maximum(u-np.maximum(4*u[:,::-1],15),0)
    res=u+2*gap*(h[:,None]==16)
    return p*np.tile(np.divide(res,u,out=np.ones_like(u),where=u>0),(1,2))

def verify():
    rng=np.random.default_rng(20261222)
    x=rng.uniform(-1,28,(8400,4))
    h=np.repeat([8,16,32],[6400,1600,400])
    x[-9:]=[[0,0,0,0],[.5,2,.5,2],[1,2,1,2],[3,2,1,2],
          [0,0,0,4],[.25,13,2,9],[30,2,24,1],[1.5,0,1,0],[10,2,4.99,0]]
    raw=torch.from_numpy(x)
    out={}
    for kind in KINDS:
        a=encode(raw,torch.from_numpy(h[:,None]),kind).numpy()
        expected=change(span(x,h),h,kind)
        err=float(abs(a-expected).max())
        assert err<1.e-11 and np.array_equal(a>B,span(x,h)>B)
        selected=torch.tensor(span(x,h)[h>8],dtype=torch.float64,requires_grad=True)
        f=remap(selected,kind,False)
        b=remap(f,kind,True)
        rt=float(abs(b.detach().numpy()-selected.detach().numpy()).max())
        assert rt<1e-11 and torch.isfinite(torch.autograd.grad(b.sum(),selected)[0]).all()
        y=torch.tensor(expected.clip(0,B),dtype=torch.float32).unsqueeze(0).requires_grad_()
        pred=decode(y,kind)[0]
        test=float(abs(pred.detach().numpy()-inverse(expected.clip(0,B),h,kind)).max())
        assert test<4e-5 and torch.isfinite(torch.autograd.grad(pred.sum(),y)[0]).all()
        # Check the actual two-bin DFL interpolation and CIoU wrapper on synthetic distances.
        idx=rng.choice(len(h),1024,replace=False)
        aa=torch.tensor(x[idx],dtype=torch.float32)
        anchor=torch.zeros_like(aa[:,:2])
        gt=torch.cat((-aa[:,:2],aa[:,2:]),1)[None]
        wh=gt[...,2:]-gt[...,:2]
        fg=(wh>0).all(-1)
        prob=torch.tensor(rng.uniform(.1,.9,(1,len(idx),1)),dtype=torch.float32)*fg[...,None]
        logits=torch.tensor(rng.normal(size=(1,len(idx),64)),dtype=torch.float32,requires_grad=True)
        box=BandRegression(16,kind)
        _,loss=box(logits,gt.clone(),anchor,gt,prob,prob.sum(),fg,None,torch.from_numpy(h[idx,None]))
        snapshot=box.capture()
        logits=logits.detach().numpy()[fg.numpy()].reshape(-1,4,16).astype(float)
        logp=logits-np.log(np.exp(logits).sum(-1,keepdims=True))
        wanted=expected[idx][fg.numpy()[0]].clip(0,B)
        mass=np.maximum(0,1-abs(wanted[...,None]-np.arange(16)))
        numeric=(-logp*mass).sum(-1).mean(1)
        np.testing.assert_allclose(snapshot[:,9],numeric,rtol=1e-5,atol=5e-6)
        assert abs(float(loss.detach())-np.average(numeric,weights=snapshot[:,8]))<1e-5
        out[kind]=dict(round_trip=rt,target_abs=err,inverse_abs=test,targets=len(numeric))
    return out

@torch.no_grad()
def probe(head,mode):
    assert isinstance(head.dfl,BandProjection) and head.dfl.mode==mode
    rng=np.random.default_rng(20261223)
    errors=[]
    for n in (400,441):
        logit=rng.normal(0,3,size=(1,64,n*21)).astype('float32')
        real=head.dfl(torch.from_numpy(logit)).transpose(1,2)[0].numpy()
        l=logit[0].T.reshape(-1,4,16).astype(float)
        z=np.exp(l-l.max(-1,keepdims=True))
        mean=(z*np.arange(16)).sum(-1)/z.sum(-1)
        steps=np.repeat([8,16,32],np.array([16,4,1])*n)
        target=inverse(mean,steps,mode)
        err=float(abs(real-target).max())
        assert err<1.2e-4,(mode,n,err)
        errors.append(err)
    return max(errors)

def replay(z,kind):
    rows,zcode,batches=(z[k].astype(float)for k in ("rows","coded","batches"))
    assert zcode.shape==(len(rows),10) and len(rows)>0 and np.isfinite(zcode).all()
    assert tuple(z["columns"][:7])==("batch","item","anchor","stride","target","width","height")
    assert z["batch_columns"][4]=="base_dfl"
    x=zcode[:,:4]
    h=rows[:,3]
    assert np.isin(h,(8.,16.,32.)).all()
    base=span(x,h)
    q=change(base,h,kind)
    assert np.array_equal(q>B,base>B)
    error=float(abs(zcode[:,4:8]-q.clip(0,B)).max())
    assert error<8e-6,error
    assert (zcode[:,8:]>=0).all() and zcode[:,8].max()<=1.001
    b=rows[:,0].astype(int)
    w=zcode[:,8]
    assert np.array_equal(np.bincount(b,minlength=len(batches)),batches[:,0])
    reduced=1.5*np.bincount(b,weights=w*zcode[:,9],minlength=len(batches))/np.maximum(1.,np.bincount(b,weights=w,minlength=len(batches)))
    difference=float(abs(reduced-batches[:,4]).max())
    assert difference<1e-5,difference
    wh=rows[:,5:7]
    thin=wh.max(1)>=4*wh.min(1)
    moved=abs(q-base).max(1)>1.e-5
    return dict(total=len(x),changed=int(moved.sum()),slender=int(thin.sum()),slender_changed=int((thin&moved).sum()),
                code_max_error=error,loss_max_error=difference,weight=float(w.sum()),excess=int((q>B).sum()))

def cross(z,observed):
    pos,r,c=(z["rows"],observed["rows"],observed["coded"])
    assert len(pos)==len(r)==len(c)
    assert np.array_equal(pos[:,:3],r[:,[0,1,3]])
    assert np.array_equal(pos[:,7:11],c[:,:4])
    np.testing.assert_allclose(pos[:,4],c[:,8],rtol=2.e-6,atol=2.e-7)
    return dict(raw_aligned=len(r))
