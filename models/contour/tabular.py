"""Small bounded readouts trained on out-of-fold candidates. Canonical coordinates use positive inward shifts."""
import numpy as np
from .features import SIGN, take_axis


def projected(geo, box):
    window = geo["window"]
    lo = window[...,:2]
    hi = window[...,2:]
    clipped = np.concatenate([np.maximum(box[...,:2],lo),np.minimum(box[...,2:],hi)],-1)
    valid = (clipped[...,2:]-clipped[...,:2]>1.).all(-1)
    return np.where(valid[...,None],clipped,box)


def orient_profiles(prof):
    return np.concatenate((prof,prof[...,::-1,:]),axis=-3)


def side_features(z, photo=False):
    # z has one flat row per selected detection, not per image.
    sides = z["sides"]
    n = len(sides)
    opposite = sides[:,[2,3,0,1]]
    cross = sides[:,[1,0,3,2]]
    cross_other = sides[:,[3,2,1,0]]
    orient = np.broadcast_to(np.array([0,1,0,1],dtype=np.float32)[None,:,None],(n,4,1))
    base = np.broadcast_to(z["features"][:,None],(n,4,z["features"].shape[-1]))
    arrays = [base,orient,sides,opposite,(cross+cross_other)*.5]
    if photo:
        axes = orient_profiles(z["profiles"])
        # Indices 8 (short) and 6 (long) correspond to the predicted edge.
        bands = np.stack([axes[:,j,2:19] if j%2==0 else axes[:,j,:17] for j in range(4)],axis=1)
        for sl in (slice(0,4),slice(4,8),slice(8,12),slice(12,17)):
            arrays.append(bands[:,:,sl].mean(2))
        arrays.append(bands[:,:,9:15].mean(2)-bands[:,:,2:6].mean(2))
    return np.concatenate(arrays,-1).reshape(4*n,-1)


def score_features(z, photo=False):
    base = z["features"]
    return np.concatenate((base,z["photo"]),-1) if photo else base


def choose(geo, mask):
    return {k:geo[k][mask] for k in ("sides","features","profiles","photo")}


def fit(geo,target,photo=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    good = (geo["score"]>=.02)&(target["overlap"]>=.45)
    ref = target["reference"][good]
    residual = take_axis((ref-geo["box"][good])*SIGN/geo["size"][good],geo["flip"][good])
    box = HistGradientBoostingRegressor(loss="absolute_error",learning_rate=.08,max_iter=65,
                                         max_leaf_nodes=8,min_samples_leaf=55,max_bins=96,
                                         l2_regularization=2,early_stopping=False,random_state=23)
    box.fit(side_features(choose(geo,good),photo),residual.clip(-.25,.25).ravel())
    select = geo["score"]>=.008
    score = HistGradientBoostingRegressor(loss="squared_error",learning_rate=.08,max_iter=70,
                                           max_leaf_nodes=9,min_samples_leaf=40,max_bins=96,
                                           l2_regularization=2,early_stopping=False,random_state=23)
    score.fit(score_features(choose(geo,select),photo),target["quality"][select])
    return dict(box=box,score=score,photo=photo)


def predict(geo,model):
    chosen = geo["score"]>=.01
    q = geo["score"].copy()
    d = np.zeros_like(geo["box"])
    if chosen.any():
        z = choose(geo,chosen)
        q[chosen] = np.clip(model["score"].predict(score_features(z,model["photo"])),.002,.999)
        side = model["box"].predict(side_features(z,model["photo"])).reshape(-1,4)
        d[chosen] = take_axis(side.clip(-.15,.15),geo["flip"][chosen])
    return q,d


def adjust(geo, d, axis="both"):
    if axis != "both":
        mask = ((geo["size"] == geo["size"].min(-1,keepdims=True)) if axis=="short"
                 else (geo["size"] > geo["size"].min(-1,keepdims=True)))
        d = d*mask
    return projected(geo,geo["box"]+d*SIGN*geo["size"])


def blend(geo,q,weight=.5):
    conf = geo["score"]
    t = np.clip((conf-.01)/.04,0.,1.)*weight
    return np.where(t>0.,conf**(1.-t)*np.maximum(q,.001)**t,conf)
