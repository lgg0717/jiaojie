"""Local spatial change of a teacher feature, expressed in its original channel space."""
import torch


def neighbors(x,axis):
    """Return coordinate-predecessor and successor with endpoint replication."""
    assert axis in (0,1) and x.ndim==4
    j=x.ndim-1-axis
    first=x.narrow(j,0,1)
    last=x.narrow(j,x.shape[j]-1,1)
    return (torch.cat((first,x.narrow(j,0,x.shape[j]-1)),j),
            torch.cat((x.narrow(j,1,x.shape[j]-1),last),j))


def dot(x,y):
    return (x*y).sum(1,keepdim=True)


def orth(x,tol):
    length=dot(x,x)
    return torch.where(length>tol,x*length.clamp_min(1.e-25).rsqrt(),torch.zeros_like(x))


@torch.no_grad()
def frame(t,axis):
    """Orthonormalize the odd and even parts of both one-cell teacher changes."""
    assert t.dtype in (torch.float32,torch.float64)
    l,r=neighbors(t,axis)
    v=r-l
    w=r+l-2*t
    tol=(dot(t,t)+dot(l,l)+dot(r,r)).clamp_min(1.e-20)*1.e-10
    u=orth(v,tol)
    z=w-u*dot(u,w)
    # Re-orthogonalization prevents cancellation when opposite neighbors are nearly collinear.
    h=orth(z-u*dot(u,z),tol)
    return u,h


def component(r,t,axis):
    u,v=frame(t,axis)
    return u*dot(r,u)+v*dot(r,v)


def energy(r,t,axis):
    u,v=frame(t,axis)
    return dot(r,u).square()+dot(r,v).square()


def sanity(device="cpu"):
    gen=torch.Generator(device=device).manual_seed(10233)
    options=dict(device=device,generator=gen,dtype=torch.float64)
    t=torch.randn(3,17,7,9,**options)
    r=torch.randn(t.shape,**options)
    for axis in (0,1):
        p=component(r,t,axis)
        test=component(r.transpose(-2,-1),t.transpose(-2,-1),1-axis)
        torch.testing.assert_close(test,p.transpose(-2,-1))
        torch.testing.assert_close(energy(r,t,axis),dot(p,p))
        torch.testing.assert_close(component(p,t,axis),p)
        torch.testing.assert_close(component(r,t*2,axis),p)
        torch.testing.assert_close(dot(r-p,p),torch.zeros_like(p[:,:1]),atol=1.e-12,rtol=0)
        for neighbor in neighbors(t,axis):
            torch.testing.assert_close(component(neighbor-t,t,axis),neighbor-t)
        x=r.detach().clone().requires_grad_(True)
        torch.testing.assert_close(torch.autograd.grad(energy(x,t,axis).sum(),x)[0],2*p)
        const=torch.ones_like(t)
        assert not component(r,const,axis).any()
        a,b=neighbors(t,axis)
        m=torch.stack([a-t,b-t],-1).permute(0,2,3,1,4)
        q=r.permute(0,2,3,1).unsqueeze(-1)
        ref=m@(torch.linalg.pinv(m)@q)
        torch.testing.assert_close(ref[...,0].permute(0,3,1,2),p,atol=1.e-10,rtol=1.e-10)
    print("Both axes, direct pseudoinverse, transpose, gradients, idempotence and degenerate cases verified",flush=True)
