"""Labelled diagnostic data are assembled outside the model from train folds only."""
from functools import lru_cache
import numpy as np
import yaml

from scripts.crossfit import folds
from scripts.crossfit.capture import file_for, verify, VIEWS
from scripts.status import ROOT
from scripts.metrics import group_metrics, match, groups, common_errors


def annotations(names, flipped=False):
    ann = []
    for name in names:
        label = folds.BASE/"labels/train"/(name[:-4]+".txt")
        assert label.resolve().parent == folds.BASE/"labels/train"
        rows = np.fromstring(label.read_text("utf-8"),sep=" ").reshape(-1,5)
        # Keep first occurrence, matching the detector training labels.
        _, idx = np.unique(rows,axis=0,return_index=True)
        rows = rows[np.sort(idx)]
        if flipped:
            rows[:,1] = 1.0 - rows[:,1]
        wh = rows[:,3:] * 640
        xy = rows[:,1:3]*640+16
        truth = np.column_stack((xy-wh/2,xy+wh/2)).astype(np.float32)
        original = rows * [1,200,200,200,200]
        ann.append(dict(name=name,source=name,size=[200,200],shape=[672,672],
                        truth=truth.tolist(),targets=original.tolist()))
    return ann


@lru_cache(maxsize=1)
def table():
    return folds.verify()


@lru_cache(maxsize=3)
def checked(k):
    return verify(k,table())["held"]


def load(k,view):
    assert k in range(3) and view in VIEWS
    names = checked(k)
    with np.load(file_for(k,view),allow_pickle=False) as a:
        obs = dict(a)
    assert len(obs["count"]) == len(names) == 432
    labels = annotations(names,flipped=view=="fliplr")
    assert sum(groups(f)["slender"].sum() for f in labels) == [183,191,185][k]
    return obs,labels


def iou(a,b):
    """N by M box overlaps. Inputs contain ordered x0,y0,x1,y1 per row."""
    box1,box2 = np.asarray(a,np.float32).reshape(-1,4),np.asarray(b,np.float32).reshape(-1,4)
    tl = np.maximum(box1[:,None,:2],box2[None,:,:2])
    br = np.minimum(box1[:,None,2:],box2[None,:,2:])
    inter = np.maximum(br-tl,0).prod(2)
    area = np.prod(box1[:,2:]-box1[:,:2],axis=1)[:,None]+np.prod(box2[:,2:]-box2[:,:2],axis=1)
    return inter/(area-inter+1e-7)


def evaluate(dets,labels):
    assert len(dets)==len(labels)
    names = yaml.safe_load((ROOT/"configs/neu.yaml").read_text("utf-8-sig"))["names"]
    frames = []
    for rows,f in zip(dets,labels,strict=True):
        rows = np.asarray(rows,np.float32).reshape(-1,6)
        assert np.isfinite(rows).all() and np.all(rows[:,2:4]>rows[:,:2])
        assert np.all((rows[:,4] > 0)&(rows[:,4]<=1)) and np.all(np.diff(rows[:,4])<=0)
        frames.append(dict(f,boxes=rows[:,:4].tolist(),scores=rows[:,4].tolist(),classes=rows[:,5].astype(int).tolist(),
                           ious=iou(f["truth"],rows[:,:4]).tolist()))
    return dict(dataset="neu",names=names,frames=frames,iou_thresholds=np.linspace(.50,.95,10,dtype=np.float32).tolist())


def report(run, details=False):
    a,p = group_metrics(run,"slender")
    b,q = group_metrics(run,"all")
    def percent(d,key):
        return 100*d[key] if d.get(key) is not None else None
    score = dict(slender=percent(a,"weighted_ap"),all=percent(b,"macro_ap"),
                 slender50=percent(a,"weighted_ap50"),slender75=percent(a,"weighted_ap75"),
                 other_slender=percent(a,"without_dominant"))
    if details:
        score.update(classes={"slender":a["classes"],"all":b["classes"]},ap_curves=dict(slender=p.tolist(),all=q.tolist()))
    return score


def native(obs):
    return [p[:n,:] for p,n in zip(obs["native"],obs["count"],strict=True)]


def targets(dets,labels,k):
    """Targets for prediction-conditioned learning. No true aspect ratio used in features."""
    n = len(labels)
    q = np.zeros((n,k),np.float32)
    overlap = np.zeros_like(q)
    ref = np.zeros((n,k,4),np.float32)
    slender = np.zeros_like(q,dtype=bool)
    run = evaluate(dets,labels)
    for i,f in enumerate(run["frames"]):
        mask = groups(f)["all"]
        m = min(k,len(f["scores"]))
        if not len(mask) or not m:
            continue
        hit = match(f,mask,run["iou_thresholds"])[:m]
        q[i,:m] = (hit>=0).mean(1)
        # Highest IoU of the predicted class, ignoring the ordering among duplicates for regression.
        same = (np.asarray(f["targets"])[:,0,None] == np.asarray(f["classes"])[None,:m])
        ov = np.asarray(f["ious"])[:,:m]*same
        j = ov.argmax(0)
        overlap[i,:m] = ov.max(0)
        ref[i,:m] = np.asarray(f["truth"])[j]
        slender[i,:m] = groups(f)["slender"][j] & (ov.max(0)>.30)
    return dict(quality=q,overlap=overlap,reference=ref,thin=slender)
