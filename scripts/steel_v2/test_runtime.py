"""Check preprocessing, standard multilabel NMS, locks and fast readout without reading validation images."""
from scripts.steel_v2 import common as C
from models.steel_v2 import runtime as V, native as N,edges as E
from models import contour_runtime as OLD
from pathlib import Path
import numpy as np
import sys,torch,cv2

def image(ds,n,part="train"):
    assert ds in C.NAMES and part in ("train",{"neu":"val","gc10":"valid"}[ds]) and Path(n).name==n
    d=C.ROOT/"data"/ds/"images"/part
    f=d/n
    assert n.endswith(".jpg") and f.resolve().parent==d
    a=cv2.imdecode(np.fromfile(f,np.uint8),cv2.IMREAD_COLOR)
    assert a.shape==(*C.RAW[ds],3)
    return a

def samples(ds,n,seed=20261228):
    return np.random.default_rng(seed).permutation(sorted(C.load(C.FOLDS[ds])["images"]))[:n].tolist()

def check_nms(device):
    rng=np.random.default_rng(41)
    kernel=N.Kernel()
    total=0
    for nc in (6,10):
        for n in (30,230,924,4851,9261):
            for scale in (0.,.0009,.002):
                a=rng.random((nc+4,n),dtype=np.float32)
                a[:2]*=660.
                a[2:4]*=180.
                a[2:4]+=1.
                a[4:]*=scale
                if scale>0:
                    a[4,:6]=[.001,.001001,.5,.7,.7,.05]
                    a[5,2]=.8
                    a[:4,3:5]=a[:4,2:3]
                raw=torch.from_numpy(a).unsqueeze(0).to(device)
                ref=V.reference(raw)[0]
                actual=kernel.nms(a)
                np.testing.assert_array_equal(actual,ref)
                total+=1
    print(device,"synthetic NMS",total,flush=True)
    return total

@torch.inference_mode()
def test(ds,device,mode):
    bundle=C.RUN/f"bundles/flat_{ds}_s42_best"
    runner=V.Detector(bundle,device,mode=mode,graph=device!="cpu",use_native=True)
    used=0
    names=samples(ds,7)
    rng=np.random.default_rng(3)
    for im in [image(ds,n) for n in names]+[rng.integers(0,256,(*C.RAW[ds],3),dtype=np.uint8)]:
        x=runner.tensor(im)
        ref=V.tensor([im],ds,device)
        torch.testing.assert_close(x,ref,atol=0,rtol=0)
        old=torch.from_numpy(OLD.preprocess(im,ds)).permute(2,0,1).contiguous().unsqueeze(0).to(device).float().div_(255.)
        torch.testing.assert_close(ref,old,atol=0,rtol=0)
        raw=runner.decode(x)
        assert raw.dtype==torch.float32 and torch.isfinite(raw).all()
        torch.testing.assert_close(raw,runner.compute(x),atol=0,rtol=0)
        a=V.reference(raw)[0]
        np.testing.assert_array_equal(a,runner.kernel.nms(raw[0].cpu().numpy()))
        pred=E.infer([a],runner.window,None,runner.trees,2,.5)[0]
        np.testing.assert_array_equal(pred,runner.forward(x))
        expect=V.original(pred,ds,.25)
        np.testing.assert_array_equal(expect,runner.predict(im))
        used+=len(a)
    try:runner.predict(np.zeros((3,2,3),np.uint8))
    except ValueError:pass
    else:raise AssertionError("invalid image accepted")
    print(ds,device,mode,used,"exact",flush=True)
    return used

if __name__=="__main__":
    C.guard()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device=sys.argv[1]
    assert device in ("cpu","cuda:0")
    count=check_nms(device)
    summary={}
    for d in C.NAMES:
        summary[d]={}
        for m in V.MODES[:2 if device=="cpu" else 3]:
            summary[d][m]=test(d,device,m)
            if device!="cpu":torch.cuda.empty_cache()
    C.save(C.OUT/"runtime"/(device.split(":")[0]+".json"),dict(tests=count,summary=summary,
        training_only=True,exact=True,code=C.hashes([Path(__file__),Path(V.__file__),Path(N.__file__),N.SOURCE,
                                                  N.dest()/"build.json",Path(E.__file__)])))
