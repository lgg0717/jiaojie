"""Read exactly one final checkpoint per fold for calibration development on train only."""
from pathlib import Path
import sys
import argparse
from collections import defaultdict

from scripts.crossfit import folds
from scripts.crossfit.trial import directory, reviewed, layout
from scripts.status import ROOT, RUNS, read_json, digest
from scripts.train import torch, timestamp
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression
import torchvision
import numpy as np
import cv2

from models.contour.evidence import collect, REFINE, POOL

STORE = RUNS / "cf_candidates"
LOCK = folds.OUT / "capture_lock.json"
VIEWS = ("original","fliplr")


def sources():
    files = [folds.LOCK, Path(__file__), ROOT/"models/contour/evidence.py",
             ROOT/"models/contour/__init__.py", ROOT/".venv/Lib/site-packages/ultralytics/utils/nms.py",
             ROOT/".venv/Lib/site-packages/ultralytics/nn/tasks.py"]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def pixels(names):
    result = []
    for name in names:
        p = folds.BASE/"images/train"/name
        assert p.resolve().parent == folds.BASE/"images/train"
        image = cv2.imread(str(p), cv2.IMREAD_COLOR)
        assert image.shape == (200,200,3) and np.array_equal(image[:,:,0],image[:,:,2])
        x = cv2.resize(image,(640,640),interpolation=cv2.INTER_LINEAR)
        result.append(cv2.copyMakeBorder(x,16,16,16,16,cv2.BORDER_CONSTANT,value=(114,114,114)))
    return torch.from_numpy(np.stack(result)[:,:,:,::-1].copy()).permute(0,3,1,2).contiguous().cuda().float()/255.


def checks(obs, raw, dets):
    baseline = non_max_suppression(raw,0.001,0.70,multi_label=True,max_det=300)
    for i, det in enumerate(dets):
        torch.testing.assert_close(det,baseline[i],rtol=0,atol=0)
        k = min(REFINE,len(det))
        rows = slice(POOL,POOL+k)
        torch.testing.assert_close(det[:k,:4],obs["boxes"][i,rows,:],rtol=0,atol=0)
        torch.testing.assert_close(det[:k,4],obs["scores"][i,rows,:].gather(1,det[:k,5:].long()).flatten(),
                                   rtol=0,atol=0)
    assert torch.isfinite(obs["dfl"]).all() and obs["dfl"].min() >= 0
    torch.testing.assert_close(obs["dfl"].sum(-1),torch.ones_like(obs["dfl"][...,0]),rtol=1e-6,atol=1e-6)


@torch.inference_mode()
def preflight():
    from models.steel import build_detector
    torch.manual_seed(912)
    m = build_detector("r0",6).eval().cuda()
    x = torch.rand(2,3,672,672,device="cuda")
    y, r = m(x)
    y[:,4:] = 0.
    y[0,4,22:125] = torch.linspace(0.99,0.01,103,device="cuda")
    y[0,5,30:45] = 0.12
    y[0,9,-60:] = torch.linspace(0.98,0.1,60,device="cuda")
    obs,dets = collect(x,(y,r),(16,16,656,656))
    checks(obs, y,dets)
    assert obs["count"][0] > REFINE and obs["count"][1] == 0
    print(timestamp(),obs["count"].tolist(),flush=True)


def file_for(k, v):
    assert k in range(3) and v in VIEWS
    return STORE / f"fold{k}_{v}.npz"


def verify(k, table):
    assert read_json(LOCK)["sources"] == sources()
    meta = reviewed(k,table)
    result = read_json(STORE/f"fold{k}.json")
    assert result["lock"] == digest(LOCK) and result["weight"] == meta["last"]
    assert result["held"] == layout(k,table)["held"]
    assert result["outputs"] == {v:digest(file_for(k,v)) for v in VIEWS}
    return result


@torch.inference_mode()
def capture(k, table):
    assert read_json(LOCK)["sources"] == sources()
    STORE.mkdir(parents=True,exist_ok=True)
    meta = reviewed(k,table)
    names = layout(k,table)["held"]
    receipt = STORE / f"fold{k}.json"
    if receipt.exists():
        verify(k,table)
        print("verified", k, flush=True)
        return
    assert all(not file_for(k,v).exists() for v in VIEWS)
    start = timestamp()
    model, ckpt = load_checkpoint(directory(k)/"weights/last.pt", device="cuda:0", fuse=True)
    assert ckpt["epoch"] == 99 and ckpt["training_only"] and model.yaml["steel_architecture"] == "r0"
    model.float().eval()
    views = {v:defaultdict(list) for v in VIEWS}
    for j in range(0,len(names),8):
        x = pixels(names[j:j+8])
        for v in VIEWS:
            image = x if v == "original" else x.flip(-1)
            raw = model(image)
            obs, dets = collect(image,raw,(16,16,656,656))
            checks(obs,raw[0],dets)
            for key,t in obs.items():
                views[v][key].append(t.cpu().numpy())
    for v in VIEWS:
        arrays = {key:np.concatenate(vs) for key,vs in views[v].items()}
        assert all(len(a)==len(names) and np.isfinite(a).all() for a in arrays.values())
        with file_for(k,v).open("xb") as dst:
            np.savez_compressed(dst,**arrays)
    folds.put(receipt,dict(lock=digest(LOCK),weight=meta["last"],held=names,started=start,finished=timestamp(),
                           outputs={v:digest(file_for(k,v)) for v in VIEWS},check="native NMS identical, FP32"))
    verify(k,table)
    print("saved",k,len(names),flush=True)


def main():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["lock","run","verify"])
    parser.add_argument("folds",type=int,nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    table = folds.verify()
    if args.action=="lock":
        assert not LOCK.exists() and not STORE.exists() and not args.folds
        preflight()
        folds.put(LOCK,dict(sources=sources(),created=timestamp(),views=VIEWS,train_only=True,
                            last_epoch=100,batch=8,device="cuda:0",precision="FP32",nms=[0.001,0.70,300]))
        print(digest(LOCK))
    else:
        for k in args.folds or range(3):
            if args.action=="run":
                capture(k,table)
            else:
                print(k,verify(k,table)["weight"])


if __name__=="__main__":
    main()
