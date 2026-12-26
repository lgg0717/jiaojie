"""Independent Haar identity, permutation and gradient checks."""
from models.cosection.detail import KINDS,pair,detail,torch
import numpy as np
def independent(p,q,k):
    H=(p+q)*.5
    D=(p-q)*.5
    if k=="mean":return H
    if k=="larger":return np.where(abs(H)>abs(D),np.sign(H)*(abs(H)+abs(D)),0.)
    return np.sign(H)*np.maximum(abs(H)-abs(D),0.)

def validate(x,k):
    a,b,c,d=[x[:,:,i::2,j::2]for i,j in ((0,0),(0,1),(1,0),(1,1))]
    return np.concatenate((independent(b-a,d-c,k),independent(c-a,d-b,k)),1)

def verify():
    grid=torch.arange(-10,11,dtype=torch.float64)
    p,q=torch.meshgrid(grid,grid,indexing="ij")
    high=0.
    x=np.random.default_rng(419).standard_normal((4,7,44,20))
    for k in KINDS:
        v=pair(p,q,k)
        np.testing.assert_array_equal(v.numpy(),independent(p.numpy(),q.numpy(),k))
        t=torch.tensor(x,requires_grad=True)
        y=detail(t,k)
        y.sum().backward()
        assert torch.isfinite(t.grad).all()
        pred=y.detach().numpy()
        high=max(float(abs(pred-validate(x,k)).max()),high)
        z=detail(t.transpose(2,3),k).transpose(2,3)
        torch.testing.assert_close(z,torch.cat(y.chunk(2,1)[::-1],dim=1),rtol=0,atol=1.e-12)
    assert high<1.e-12
    assert not pair(torch.ones(1),torch.zeros(1),"shared").item()
    assert not pair(torch.ones(1),-torch.ones(1),"shared").item()
    return dict(kernel_max=high,pairs=p.numel(),gradient=True)

if __name__=="__main__":print(verify())
