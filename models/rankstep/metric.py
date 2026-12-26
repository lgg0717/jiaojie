"""Block-wise conditioning with a reciprocal matrix pair. No inference-time operations."""
import torch

KEYS=tuple(f"model.23.cv2.{level}.{stage}"for level in range(3)for stage in range(2))
WIDTHS=(64,64,128,64,256,64)
MODES=("cross","off","along","both")
def tensors(model):
    result=[]
    for key,c in zip(KEYS,WIDTHS,strict=True):
        dw,pw=model.get_submodule(key)
        assert dw.groups==dw.in_channels==c and dw.bias is None and pw.conv.bias is None
        assert dw.weight.shape==(4*c,1,3,3)and pw.conv.weight.shape==(64,c*4,1,1)
        result.extend((dw.weight,pw.conv.weight))
    return tuple(result)

def pack(grads):
    d=[];p=[]
    assert len(grads)==12
    for j,n in enumerate(WIDTHS):
        d.append(grads[j*2].reshape(n,4,9))
        p.append(grads[j*2+1].reshape(64,n,4).permute(1,2,0))
    return torch.cat(d),torch.cat(p) # pw transposed, same leading dimensions

def moment(tasks):
    """Two Gram blocks of 3 loss gradients for each input channel."""
    blocks=[]
    for values in zip(*tasks,strict=True):
        g=torch.stack(values).double()
        batch=g.permute(1,0,2,3).reshape(g.shape[1],12,-1)
        m=(batch@batch.transpose(-1,-2)).view(g.shape[1],3,4,3,4).permute(1,3,0,2,4)
        blocks.append(.5*(m+m.transpose(-1,-2)))
    return torch.stack(blocks,2)

def trace(x):
    return x.diagonal(dim1=-2,dim2=-1).sum(-1)

def calibrate(m,mode):
    assert m.ndim==6 and m.shape[:3]==(3,3,2)and m.shape[-2:]==(4,4)
    assert mode in MODES
    if mode=="off":return torch.zeros_like(m[0,0,0])
    if mode=="both":
        gj=.5*(m[0,1]+m[0,2])
        jj=.25*(m[1,1]+m[2,2]+m[1,2]+m[2,1])
    else:
        k=1 if mode=="cross" else 2
        gj=m[0,k]
        jj=m[k,k]
    gg=m[0,0]
    a=trace(gg).sum(0).clamp_min(0.)
    b=trace(jj).sum(0).clamp_min(0.)
    valid=(a>0)&(b>0)
    denom=(a*b).sqrt().clamp_min(1.e-100)
    cosine=trace(gj).sum(0)/denom
    H=(gj[1]-gj[0])/denom[:,None,None]-(cosine/a.clamp_min(1.e-100))[:,None,None]*(gg[1]-gg[0])
    H=torch.where(valid[:,None,None],H,0.)
    assert torch.isfinite(H).all() and torch.linalg.matrix_norm(H).max()<=1+1.e-7
    return H

def factors(H):
    values,Q=torch.linalg.eigh(H.double())
    left=lambda v:(Q*torch.exp(v).unsqueeze(-2))@Q.transpose(-1,-2)
    return torch.stack((left(-values),left(values)))

def power(pair):
    return sum(a.square().sum((-1,-2))for a in pair)

def rotate(pair,op):
    moved=(op[0]@pair[0],op[1]@pair[1])
    before=power(pair);after=power(moved)
    scale=torch.where(before>0,(before/after.clamp_min(torch.finfo(after.dtype).tiny)).sqrt(),torch.ones_like(before))
    return tuple(a*scale[:,None,None]for a in moved)
