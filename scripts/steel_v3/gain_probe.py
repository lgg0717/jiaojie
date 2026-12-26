"""Isolated numerical checks, no optimizer steps, no development images."""
from scripts.steel_v3 import gain_data as D,ops
from scripts.steel_v3.gain_data import C,M,OUT
from pathlib import Path
import torch,numpy as np

def init():
    C.guard();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)

def flags():
    return dict(deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn=torch.backends.cudnn.allow_tf32,matmul=torch.backends.cuda.matmul.allow_tf32,
        benchmark=torch.backends.cudnn.benchmark)

def estimate(ds):
    y=torch.rand(1,4+len(C.NAMES[ds]),8400);y[:,:4]=torch.tensor([250.,360.,27.,320.]).view(1,4,1)
    im=torch.rand(1,3,640,640)
    count=ops.Count();count.views=count.views|{"t"}  # rank-2 transpose view
    head=M.Gain((0,0,640,640),(640,640))
    with torch.no_grad(),count:out=head(y,im)
    assert not count.other,count.other
    n=sum(p.numel() for p in head.parameters())
    fixed=sum(p.numel() for p in head.buffers())+256
    ops_new=[n+fixed,sum(count.values.values())]
    total=[v+w for v,w in zip(ops_new,C.COMPACT[ds])]
    return dict(base=C.BASE[ds],compact=C.COMPACT[ds],new_trainable=n,charged_constants=fixed,
        extra=ops_new,operator_counts=dict(count.values),total=total,
        reduction=[100*(1-a/b) for a,b in zip(total,C.BASE[ds])])

def formula():
    rng=np.random.default_rng(911)
    low=rng.uniform(100,250,(8192,2))
    wh=rng.uniform(10,300,(8192,2))
    center=low+.5*wh+rng.uniform(-1.3,1.3,wh.shape)*wh
    half=wh*rng.uniform(.05,1.6,wh.shape)
    box=np.column_stack((low,low+wh))
    gt=np.column_stack((center-half,center+half))
    def iou(b,g):
        t=(np.minimum(b[...,2:],g[...,2:])-np.maximum(b[...,:2],g[...,:2])).clip(0).prod(-1)
        return t/((b[...,2:]-b[...,:2]).prod(-1)+(g[...,2:]-g[...,:2]).prod(-1)-t)
    base=iou(box,gt)
    head=M.Gain([0,0,640,640],[640,640])
    geo=head.geometry(torch.from_numpy(box))
    z,iq,dis,j=D.targets(geo,torch.from_numpy(gt))
    a,k=M.lattice()
    act=np.rint(a.numpy().astype(float)/.04)*.04
    mat=np.rint(k.numpy().astype(float)/.04)*.04
    num=z[...,:10].flatten(-2).numpy()@mat
    den=z[...,10:20].flatten(-2).numpy()@mat
    spread=wh*np.eye(2)[wh.argmin(-1)]
    test=box[:,None,:]+np.concatenate((-act[None,:,:1]*spread[:,None,:],act[None,:,1:]*spread[:,None,:]),-1)
    ref=iou(test,gt[:,None,:])
    reconstructed=base[:,None]+num/(1+den)
    gap=np.abs(ref-reconstructed)
    assert gap.max()<2e-12 and (1+den).min()>.5999
    np.testing.assert_allclose(j.numpy().ravel(),base,atol=2e-12)
    table=ref.reshape(-1,11,11)
    for n,v in enumerate((table[:,:,5],table[:,5,:])):
        np.testing.assert_allclose(iq[:,n,::2].numpy(),v,atol=2e-12)
    return dict(pairs=len(box),actions=len(act),max_abs=float(gap.max()),mean_abs=float(gap.mean()),
                denominator_min=float((1+den).min()),additive_max=float(np.abs(ref-base[:,None]-num).max()))

def test(device):
    torch.manual_seed(1121)
    m=M.Gain(C.WINDOW["neu"],C.SHAPE["neu"]).to(device)
    y=torch.rand(2,10,220,device=device)
    y[:,:2]=y[:,:2]*580+46
    y[:,2:4]=y[:,2:4]*210+13
    x=torch.rand(2,3,672,672,device=device)
    def flip(z):
        q=z.clone();q[:,0]=672-z[:,0]
        return q
    with torch.no_grad():
        u=m(y,x)
        v=flip(m(flip(y),x.flip(-1)))
        a=[1,0,3,2,4,5,6,7,8,9]
        p=m(y[:,a],x.transpose(-1,-2))[:,a]
        r=m(y,1-x)
        for z in (v,p,r):torch.testing.assert_close(z,u,atol=.004,rtol=.00001)
        dark=y.clone();dark[:,4:]=.001
        assert torch.equal(dark,m(dark,x))
        out=y.clone();out[:,:2]=-400
        assert torch.equal(out,m(out,x))
        assert torch.isfinite(u).all() and (u[:,2:4]>0).all() and u[:,4:].amin()>=0 and u[:,4:].amax()<=1.
        data=m.localize(y,x)
        for arm in M.ARMS:
            b=m.emit(y,data,arm);assert b.isfinite().all() and b[:,4:].amax()<=1.
    return dict(mirror=float((u-v).abs().max()),transpose=float((u-p).abs().max()),
                inversion=float((u-r).abs().max()),inactive_exact=True)
def probe():
    init()
    print("formula",r:=formula())
    print("cost",budget:=estimate("neu"))
    assert min(budget["reduction"])>=25.
    devices={q:test(q) for q in ("cpu","cuda:0")}
    print("devices",devices)
    x,info=D.cache("neu",0,quick=True)
    losses={}
    for kind in M.TYPES:
        torch.manual_seed(912)
        m=M.Gain(C.WINDOW["neu"],C.SHAPE["neu"],kind).cuda()
        batch=D.batches(x,kind)
        loss=D.loss(kind,m.fc(batch[0]),*batch[1:])
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters())
        losses[kind]=float(loss.detach())
    print("gradient check",losses)
    C.save(OUT/"probe.json",dict(formula=r,budget=budget,synthetic=devices,flags=flags(),
        data=info,only_training=True,no_update=True,gradient=losses,files=C.hashes(
            [Path(p.__file__) for p in (M,C,D,D.B,ops)]+[Path(__file__)])))
if __name__=="__main__":probe()
