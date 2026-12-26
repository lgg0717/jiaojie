"""Synthetic tests and an unfused square-640 arithmetic estimate for the joint interval head."""
from scripts.steel_v2 import common as C
from models.steel_v3 import parity as M
from scripts.steel_v3.ops import Count
import torch,sys,numpy as np
from pathlib import Path

def estimate(ds):
    nc=len(C.NAMES[ds])
    m=M.Interval([0,0,640,640],[640,640])
    y=torch.rand(1,nc+4,8400)
    y[:,:4]=torch.tensor([280.,310.,23.,421.]).view(1,4,1)
    im=torch.rand(1,3,640,640)
    counter=Count()
    with torch.inference_mode(),counter:out=m(y,im)
    assert out.isfinite().all() and not counter.other,counter.other
    n=sum(q.numel() for q in m.parameters())
    constants=sum(q.numel() for q in m.buffers())+256
    added=[n+constants,sum(counter.values.values())]
    total=[v+w for v,w in zip(added,C.COMPACT[ds])]
    return dict(base=C.BASE[ds],compact=C.COMPACT[ds],new_trainable=n,charged_constants=constants,
        extra=added,operator_counts=dict(counter.values),total=total,reduction=[100*(1-a/b) for a,b in zip(total,C.BASE[ds])])

def mirror(y):
    b=y.clone();b[:,0]=672-b[:,0]
    return b
def test(device):
    torch.manual_seed(1912)
    layer=M.Interval(C.WINDOW["neu"],C.SHAPE["neu"]).to(device)
    y=torch.rand(3,10,400,device=device)
    y[:,:2]=y[:,:2]*580+46;y[:,2:4]=y[:,2:4]*220+16
    im=torch.rand(3,3,672,672,device=device)
    a=layer(y,im)
    b=mirror(layer(mirror(y),im.flip(-1)))
    v=layer(y,1-im)
    errors=dict(mirror=float((b-a).abs().detach().max()),inversion=float((v-a).abs().detach().max()))
    torch.testing.assert_close(a,b,atol=.002,rtol=.00001)
    torch.testing.assert_close(a,v,atol=.0003,rtol=.00001)
    index=[1,0,3,2,4,5,6,7,8,9]
    t=layer(y[:,index],im.transpose(-1,-2))[:,index]
    torch.testing.assert_close(t,a,atol=.0007,rtol=.00001)
    errors["transpose"]=float((t-a).abs().detach().max())
    z=y.clone();z[:,4:]=.001
    torch.testing.assert_close(z,layer(z,im),rtol=0,atol=0)
    assert a.isfinite().all() and torch.all(a[:,2:4]>0)
    boxes=y[:,:4,:64].transpose(1,2);boxes=torch.cat((boxes[...,:2],boxes[...,:2]+boxes[...,2:]),-1)
    inputs=layer.features(im,boxes,y[:,4,:64,None])
    for kind in M.TYPES:
        m=M.Interval(C.WINDOW["neu"],C.SHAPE["neu"],kind).to(device)
        z=m.logits(inputs);loss=m.objective(z,torch.randn(3,64,2,2,device=device)*.1,torch.ones(3,64,1,device=device))
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in m.parameters())
    print("synthetic",device,errors,flush=True)
    return errors
def main():
    C.guard();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    result=estimate("neu");print("cost",result,flush=True)
    assert min(result["reduction"])>=25
    tests={q:test(q) for q in ("cpu","cuda:0")}
    C.save(C.ROOT/"reports/steel_v3/parity/probe.json",dict(synthetic=tests,budget=result,files=C.hashes([
      Path(__file__),C.ROOT/"scripts/steel_v3/ops.py",Path(M.__file__),C.ROOT/"models/steel_v3/sections.py"])))
if __name__=="__main__":main()
