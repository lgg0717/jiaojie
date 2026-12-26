"""Train on proposals with known perturbation, then evaluate transfer to held-out candidate folds."""
import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="2")
from scripts.crossfit import screen,perturb,folds,samples
from scripts.status import digest,ROOT,RUNS
from scripts.train import torch,timestamp
from models.contour import axis,tabular
from models.contour.features import take_axis,wh4,SIGN,apply_rows
from torch import optim
from pathlib import Path
import numpy as np
import cv2
import sys

SEED = 20261225
METHODS = ("aligned","transposed","blind")


def ready():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2)
    cv2.setNumThreads(1)


def files():
    code = [Path(__file__),Path(axis.__file__),Path(perturb.__file__),Path(tabular.__file__),
            ROOT/"models/contour/features.py",Path(samples.__file__),folds.MANIFEST]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in code}


def inputs(profile,box,window,flip,kind):
    assert kind in METHODS
    if kind=="transposed": profile=profile[:,::-1]
    if kind=="blind": profile=np.zeros_like(profile)
    return axis.inputs(*(torch.from_numpy(np.array(t,copy=True)) for t in (profile,box,window,flip)))


def synthetic(x,take,kind):
    box,ref,flip = x["box"][take],x["ref"][take],x["flip"][take]
    window = np.broadcast_to(np.array([16,16,656,656],np.float32),box.shape)
    ground = take_axis((ref-box)*SIGN/wh4(box),flip)
    return inputs(x["p"][take],box,window,flip,kind)+(torch.from_numpy(ground.clip(-.35,.35)),)


def fit(data,epochs=15,model=None,lr=.003,device="cpu"):
    torch.manual_seed(SEED)
    if model is None:
        model=axis.AxisEstimator()
    model=model.train().to(device)
    data=tuple(t.to(device) for t in data)
    opt=optim.AdamW(model.parameters(),lr=lr,weight_decay=.003)
    scheduler=optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=lr/10)
    loss_hist=[]
    for ep in range(epochs):
        curves=[]
        for idx in torch.randperm(len(data[0]),device=device).split(256):
            p,m,r,y=(t[idx] for t in data)
            delta,sigma=model(p,m,r)
            loss=model.objective(delta,sigma,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            curves.append(loss.detach())
        scheduler.step()
        loss_hist.append(torch.stack(curves).mean().item())
        if not np.isfinite(loss_hist[-1]): raise FloatingPointError("Loss not finite")
    return model.cpu().eval(),loss_hist


@torch.inference_mode()
def infer(model,features,flip):
    preds=[]
    for j in range(0,len(flip),512):
        preds.append(torch.stack(model(*(a[j:j+512] for a in features)),1))
    both = torch.cat(preds).numpy()
    return tuple(take_axis(both[:,i],flip) for i in (0,1))


def probe(kinds=METHODS):
    ready()
    x=perturb.examples()
    held=x["fold"]==0
    res={}
    ref=x["ref"][held]
    size=wh4(ref)
    thin = size.max(1)>=4*size.min(1)-1e-4
    assert int(thin.sum())==1098
    for kind in kinds:
        start=timestamp()
        model,history=fit(synthetic(x,~held,kind))
        val=synthetic(x,held,kind)
        d,sigma=infer(model,val[:3],x["flip"][held])
        box=x["box"][held]
        y=box+SIGN*wh4(box)*d
        row=dict(all=perturb.measure(y,ref),slender=perturb.measure(y[thin],ref[thin]),
                 params=sum(t.numel() for t in model.parameters()),loss=history,
                 avg_sigma=float(np.mean(sigma)),started=start,finished=timestamp())
        print(timestamp(),kind,row["params"],row["slender"],row["all"]["iou"],flush=True)
        res[kind]=row
        path=screen.OUT/f"axis_{kind}.json"
        if not path.exists():
            folds.put(path,dict(positive_control_only=True,training_only=True,method=kind,
                                held_out=0,seed=SEED,code=files(),result=row))
        else:
            old=folds.read_json(path)
            assert old["code"]==files() and old["result"]["slender"]==row["slender"]
    return res


if __name__=="__main__":
    probe(sys.argv[1:] or METHODS)
