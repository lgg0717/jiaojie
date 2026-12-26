"""Check packed multipliers against double accumulations, then real train images, before a deployment comparison."""
from scripts.steel_v2 import common as C, test_runtime as I, package as P
from models.steel_v2 import spatial as W, runtime as V, compiler as NV
import torch,cv2,sys,numpy as np,gc
from torch.nn import functional as F
from pathlib import Path
OUT=C.OUT/"spatial"
DEV="cuda:0"

def files():
    return C.hashes([Path(__file__),Path(W.__file__),Path(NV.__file__),NV.SOURCE,Path(V.__file__),Path(I.__file__),
            *[P.folder(d,42,"flat")/"manifest.json" for d in C.NAMES]])

@torch.inference_mode()
def test_op(dtype):
    torch.manual_seed(71)
    results=[]
    for c,h,w in [(8,1,1),(8,7,5),(16,3,10),(32,11,21),(64,22,42),(80,41,42),(96,44,84),(256,21,21)]:
        for s in (1,2):
            conv=torch.nn.Conv2d(c,c*4,3,stride=s,padding=1,groups=c,bias=False,device=DEV,dtype=dtype).eval()
            layer=W.Spatial(conv)
            assert layer.packed.numel()==conv.weight.numel()
            for layout in ("dense","crop","ordinary"):
                x=torch.randn(1,h,w,c*2 if layout=="crop" else c,device=DEV,dtype=dtype)
                if layout=="crop":x=x[...,c:]
                x=x.permute(0,3,1,2)
                if layout=="ordinary":x=x.contiguous()
                out=layer(x)
                # Direct independent accumulation, including zero padding.
                a=F.pad(x.cpu().double(),(1,1,1,1))
                ref=torch.zeros(1,c,4,*out.shape[2:],dtype=torch.float64)
                values=conv.weight.detach().cpu().double().view(c,4,3,3)
                for u in range(3):
                    for v in range(3):
                        ref+=a[:,:,None,u:u+h:s,v:v+w:s]*values[None,:,:,u,v,None,None]
                q=out.cpu().double()
                t=ref.reshape_as(q)
                if dtype==torch.float32:torch.testing.assert_close(q,t,rtol=1.e-6,atol=1.e-6)
                else:torch.testing.assert_close(q,t,rtol=.0006,atol=1.e-6)
                assert out.is_contiguous(memory_format=torch.channels_last)
                results.append(dict(c=c,h=h,w=w,stride=s,layout=layout,max_error=(q-t).abs().max().item(),
                     exact_rounded=int((out.cpu()==t.to(dtype)).sum()),size=out.numel()))
    print(dtype,len(results),"layer checks, max error",max(v["max_error"] for v in results),flush=True)
    return results

@torch.inference_mode()
def check(ds,mode):
    b=P.folder(ds,42,"flat")
    e=W.Detector(b,DEV,mode,True,True)
    v=V.Detector(b,DEV,mode,True,True)
    actual=e.compute.net
    assert len([m for m in actual.modules() if type(m) is W.Spatial])==27
    assert sum(t.numel() for t in actual.state_dict().values())==sum(t.numel() for t in v.compute.net.state_dict().values())
    names=I.samples(ds,12)
    matched=0;total=0;classes=0;delta=[]
    for n in names:
        im=I.image(ds,n)
        x=e.tensor(im)
        torch.testing.assert_close(x,V.tensor([im],ds,DEV),atol=0,rtol=0)
        raw=e.decode(x).clone()
        torch.testing.assert_close(raw,e.compute(x),atol=0,rtol=0)
        assert torch.isfinite(raw).all()
        native=V.reference(raw)[0]
        np.testing.assert_array_equal(native,e.kernel.nms(raw[0].cpu().numpy()))
        ref=V.edges.infer([native],e.window,None,e.trees,2,.5)[0]
        np.testing.assert_array_equal(ref,e.forward(x))
        pred=e.predict(im,.25)
        np.testing.assert_array_equal(pred,V.original(ref,ds,.25))
        old=v.forward(x)
        total+=len(ref)
        matched+=int(np.array_equal(ref,old))
        classes+=int(np.array_equal(old[old[:,4]>=.25,5],pred[:,5]))
        z=(raw[:,4:]-v.decode(x)[:,4:]).abs()
        delta.append([z.amax().item(),z.mean().item()])
    print(ds,mode,"frames",len(names),"identical",matched,"class order at threshold",classes,flush=True)
    return dict(teacher_needed=False,frames=names,count=total,deterministic=True,same_as_reference=True,
                original_backend_exact=matched,common_classes=classes,delta=delta)

if __name__=="__main__":
    C.guard()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    assert not sys.argv[1:]
    checks={str(q):test_op(q) for q in (torch.float32,torch.float16)}
    frames={}
    for d in C.NAMES:
        for mode in ("nhwc","mixed"):
            frames[d+"_"+mode]=check(d,mode)
            gc.collect();torch.cuda.empty_cache()
    C.save(OUT/"train_check.json",dict(training_only=True,files=files(),op=checks,images=frames,
          kernel=W.kernels(torch.device(DEV)).info,gpu=torch.cuda.get_device_name(),torch=torch.__version__))
