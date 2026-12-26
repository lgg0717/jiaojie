"""Portable regression tree readout. Deployment needs only NumPy arrays of fixed size."""
import numpy as np


def export(model):
    """Flatten numerical trees; reject categorical inputs or missing-value policies during deployment."""
    feature,threshold,left,right,value = [],[],[],[],[]
    roots=[]
    assert model.n_trees_per_iteration_==1 and model.is_categorical_ is None
    maximum=0
    for (pred,) in model._predictors:
        a=pred.nodes
        root=len(feature)
        roots.append(root)
        leaf=a["is_leaf"].astype(bool)
        assert not a["is_categorical"].any()
        feature.extend(np.where(leaf,-1,a["feature_idx"].astype(int)).tolist())
        threshold.extend(a["num_threshold"].tolist())
        self_id=np.arange(len(a))
        left.extend((root+np.where(leaf,self_id,a["left"])).tolist())
        right.extend((root+np.where(leaf,self_id,a["right"])).tolist())
        value.extend(a["value"].tolist())
        maximum=max(maximum,int(a["depth"].max()))
    return dict(roots=np.array(roots,np.int32),feature=np.array(feature,np.int32),
                left=np.array(left,np.int32),right=np.array(right,np.int32),
                threshold=np.array(threshold,np.float64),value=np.array(value,np.float64),
                baseline=np.array(model._baseline_prediction,dtype=np.float64).reshape(1),
                depth=np.array([maximum],np.int32),dim=np.array([model.n_features_in_],np.int32))


def validate(forest):
    feature=forest["feature"]
    n=len(feature)
    assert 0 < n <= 10000 and len(forest["roots"])<=100
    assert all(a.dtype.kind in "fi" and a.ndim==1 and np.isfinite(a).all() for a in forest.values())
    assert all(len(forest[k])==n for k in ("left","right","value","threshold"))
    assert all((forest[k]>=0).all() and (forest[k]<n).all() for k in ("left","right","roots"))
    assert (feature>=-1).all() and (feature<forest["dim"][0]).all()
    assert 0 < forest["depth"][0] < 32
    return dict(nodes=n,depth=int(forest["depth"][0]),trees=len(forest["roots"]),
                constants=sum(a.size for a in forest.values()),bytes=sum(a.nbytes for a in forest.values()))


def predict(forest,x):
    assert x.ndim==2 and x.shape[1]==forest["dim"][0] and np.isfinite(x).all()
    ids = np.broadcast_to(forest["roots"],(len(x),len(forest["roots"])))
    feat=forest["feature"]
    data=np.asarray(x,dtype=np.float64)
    idx=np.arange(len(x))[:,None]
    for _ in range(int(forest["depth"][0])):
        go_left=data[idx,feat[ids]]<=forest["threshold"][ids]
        ids=np.where(go_left,forest["left"][ids],forest["right"][ids])
    assert (feat[ids]==-1).all()
    values=forest["value"][ids]
    initial=np.full((len(x),1),forest["baseline"][0])
    return np.cumsum(np.concatenate((initial,values),axis=1),axis=1)[:,-1]


def bundle(models):
    return {f"{name}_{key}":v for name,m in models.items() for key,v in export(m).items()}


def read(data,name):
    return {k[len(name)+1:]:v for k,v in data.items() if k.startswith(name+"_")}
