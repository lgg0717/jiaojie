"""Train-only positive-control experiment: can intensity profiles undo known artificial side noise?"""
from scripts.crossfit import screen, samples, folds
from models.contour.features import SIGN, wh4, profiles, take_axis
from models.contour.tabular import orient_profiles
from scripts.status import ROOT, digest
from pathlib import Path
import numpy as np
import cv2
from sklearn.ensemble import HistGradientBoostingRegressor


def examples():
    table = folds.verify()
    rng = np.random.default_rng(20261224)
    names = sorted(table)
    labels = samples.annotations(names)
    parts = []
    for off in range(0,len(names),32):
        rr,images,fold = [],[],[]
        for y in labels[off:off+32]:
            im = cv2.imread(str(folds.BASE/"images/train"/y["name"]),cv2.IMREAD_COLOR)
            im = cv2.resize(im,(640,640),interpolation=cv2.INTER_LINEAR)
            im = cv2.resize(im,(200,200),interpolation=cv2.INTER_LINEAR)[:,:,0]
            for t in y["truth"]:
                rr.append(t)
                images.append(im)
                fold.append(table[y["name"]]["fold"])
        ref = np.array(rr,dtype=np.float32)[:,None]
        noise = rng.normal(scale=.10,size=(len(rr),6,4)).clip(-.25,.25).astype(np.float32)
        box = ref+noise*wh4(ref)
        size = wh4(box)
        flip = size[...,0]>size[...,1]
        win = np.broadcast_to(np.asarray([16,16,656,656],np.float32),(len(rr),4))
        obs = dict(image=np.stack(images),window=win)
        p,_ = profiles(obs,dict(box=box,flip=flip))
        parts.append(dict(ref=np.broadcast_to(ref,box.shape),box=box,flip=flip,
                          fold=np.broadcast_to(np.array(fold)[:,None],flip.shape),p=p))
    return {k:v.reshape(-1,*v.shape[2:]) for k,v in screen.combine(parts).items()}


def features(x,kind):
    size = take_axis(wh4(x["box"]),x["flip"])
    margin = (x["box"]-np.array([[16,16,656,656]],np.float32))*SIGN/wh4(x["box"])
    m = take_axis(margin,x["flip"])
    feat = [size,size[:,[1,0,3,2]],m,m[:,[2,3,0,1]],np.broadcast_to([0,1,0,1],m.shape)]
    a = np.stack(feat,axis=-1).astype(np.float32)
    if kind!="geometry":
        p = orient_profiles(x["p"])
        if kind=="transpose":
            p = p[:,[1,0,3,2]]
        # Same number of samples and statistics for both directions.
        v = np.concatenate([p[:,:,i:i+4].mean(2) for i in (0,4,8,12,16,20,24,28,32)],-1)
        a = np.concatenate((a,v),-1)
    return a


def measure(est,gt):
    shape = wh4(gt)[:,:2]
    predicted = wh4(est)[:,:2]
    wh = np.maximum(0,np.minimum(est[:,2:],gt[:,2:])-np.maximum(est[:,:2],gt[:,:2]))
    inter = wh.prod(1)
    iou = inter/(shape.prod(1)+predicted.prod(1)-inter)
    diff = (est-gt).reshape(-1,2,2)
    center = np.abs(diff.mean(1))/shape
    extent = np.abs(predicted-shape)/shape
    short = (shape[:,0]>shape[:,1]).astype(int)
    idx = np.arange(len(short))
    return dict(n=len(gt),iou=float(iou.mean()),iou85=float((iou>=.85).mean()),
                center_s=float(center[idx,short].mean()),center_l=float(center[idx,1-short].mean()),
                size_s=float(extent[idx,short].mean()),size_l=float(extent[idx,1-short].mean()))


def run():
    cv2.setNumThreads(1)
    x = examples()
    val = x["fold"]==0
    ref,box = x["ref"],x["box"]
    y = take_axis((ref-box)*SIGN/wh4(box),x["flip"]).clip(-.35,.35)
    result = {}
    for mode in ("unaltered","geometry","transpose","aligned"):
        pred = box[val].copy()
        if mode!="unaltered":
            data = features(x,mode)
            m = HistGradientBoostingRegressor(loss="absolute_error",learning_rate=.10,max_iter=60,
                                               max_leaf_nodes=10,min_samples_leaf=60,max_bins=64,
                                               l2_regularization=2,early_stopping=False,random_state=23)
            m.fit(data[~val].reshape(-1,data.shape[-1]),y[~val].reshape(-1))
            coeff = m.predict(data[val].reshape(-1,data.shape[-1])).reshape(-1,4)
            delta = take_axis(coeff,x["flip"][val]).clip(-.20,.20)
            pred += delta*SIGN*wh4(pred)
        gt = ref[val]
        wh = wh4(gt)
        thin = wh.max(1)>=4*wh.min(1)-1e-4
        result[mode] = dict(all=measure(pred,gt),slender=measure(pred[thin],gt[thin]))
        print(mode,result[mode]["slender"],flush=True)
    folds.put(screen.OUT/"artificial.json",dict(synthetic=True,train_only=True,holdout_fold=0,
              source=digest(folds.MANIFEST),code={str(p.relative_to(ROOT)):digest(p) for p in
              [Path(__file__),ROOT/"models/contour/features.py",ROOT/"models/contour/tabular.py",
               ROOT/"scripts/crossfit/samples.py"]},training_instances=int(sum(~val)),results=result))


if __name__=="__main__":
    run()
