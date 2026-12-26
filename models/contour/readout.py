"""Deployment entry points. No label reader or training code is imported by this module."""
from pathlib import Path
import numpy as np
import torch
from . import transverse
from .axis import AxisEstimator, inputs
from .evidence import collect
from .features import batch_features, apply_rows
from . import tabular as tab, forest, fusion


def load_axis(path):
    with np.load(Path(path),allow_pickle=False) as src:
        state={k:torch.from_numpy(v) for k,v in src.items()}
    model=AxisEstimator()
    model.load_state_dict(state,strict=True)
    assert all(t.isfinite().all() for t in model.state_dict().values())
    return model.eval()


def load_trees(path):
    with np.load(Path(path),allow_pickle=False) as src:
        data=dict(src)
    for prefix in ("score","box"):
        if any(k.startswith(prefix+"_") for k in data):
            forest.validate(forest.read(data,prefix))
    return data


def raw(obs):
    return [a[:n] for a,n in zip(obs["native"],obs["count"],strict=True)]


def tree_only(geo,trees,photo,stage,weight):
    mask=geo["score"]>=.01
    q=geo["score"].copy()
    d=np.zeros_like(geo["box"])
    if mask.any():
        z=tab.choose(geo,mask)
        if stage!="box":
            x=tab.score_features(z,photo)
            q[mask]=forest.predict(forest.read(trees,"score"),x).clip(.002,.999)
        if stage!="score":
            x=tab.side_features(z,photo)
            a=forest.predict(forest.read(trees,"box"),x).reshape(-1,4)
            d[mask]=tab.take_axis(a.clip(-.15,.15),geo["flip"][mask])
    return tab.adjust(geo,d) if stage!="score" else None,tab.blend(geo,q,weight) if stage!="box" else None


@torch.inference_mode()
def from_profiles(geo,model,kind):
    ok=geo["score"]>=.01
    delta=np.zeros_like(geo["box"])
    sigma=np.full_like(delta,.1)
    if ok.any():
        prof=geo["profiles"][ok]
        if kind=="transposed": prof=prof[:,::-1]
        if kind=="blind": prof=np.zeros_like(prof)
        a=inputs(*(torch.from_numpy(np.array(x,copy=True)) for x in
                 (prof,geo["box"][ok],geo["window"][ok],geo["flip"][ok])))
        d,s=model(*a)
        delta[ok]=tab.take_axis(d.numpy(),geo["flip"][ok])
        sigma[ok]=tab.take_axis(s.numpy(),geo["flip"][ok])
    return delta,sigma


def batch(obs,spec,model=None,trees=None):
    assert set(obs)=={"native","image","count","scores","ids","boxes","window","dfl","stride"}
    mode=spec["family"]
    rows=raw(obs)
    if mode=="off": return rows
    if mode=="axis":
        return transverse.predict(obs,model,spec["kind"],spec["move"],spec["quality"])
    if mode=="simple":
        geo=transverse.geometry(obs)
        if spec["move"]=="clip":
            return apply_rows(rows,boxes=tab.projected(geo,geo["box"]))
        assert spec["move"]=="vote"
        geo=batch_features(obs,image=False)
        return apply_rows(rows,boxes=tab.projected(geo,geo["vote"]))
    if mode=="tree":
        geo=batch_features(obs,image=spec["photo"])
        if not spec["photo"]:
            for key in ("profiles","photo"):
                geo[key]=np.zeros_like(geo["score"])
        b,s=tree_only(geo,trees,spec["photo"],spec["stage"],spec["weight"])
        return apply_rows(rows,b,s)
    if mode in ("fusion","adapt"):
        geo=batch_features(obs,image=True)
        d,s=from_profiles(geo,model,spec["kind"])
        if mode=="fusion":
            if "axis" in spec:
                assert spec["axis"] in ("short","long") and spec["stage"]=="both"
                shift=fusion.residual(geo,d,s,forest.read(trees,"box"))
                q=fusion.confidence(geo,d,s,shift,forest.read(trees,"score"))
                return apply_rows(rows,tab.adjust(geo,shift,spec["axis"]),tab.blend(geo,q,spec["weight"]))
            return fusion.postprocess(geo,d,s,trees,rows,spec["stage"],spec["weight"])
        y=tab.adjust(geo,d*spec["shift"])
        b=None
        if spec["stage"]=="both":
            _,b=tree_only(geo,trees,True,"score",spec["weight"])
        elif spec["stage"]=="sigma":
            b=(geo["score"]*np.exp(np.clip((.1-s.mean(-1))*3.,-.5,.5))).clip(0,.99999)
        else:
            assert spec["stage"]=="box"
        return apply_rows(rows,y,b)
    raise ValueError(mode)


def predict(obs,spec,model=None,trees=None,chunk=8):
    rows=[]
    assert 0<chunk<=24
    for j in range(0,len(obs["count"]),chunk):
        rows.extend(batch({k:a[j:j+chunk] for k,a in obs.items()},spec,model,trees))
    return rows


@torch.inference_mode()
def forward(inputs,detector,window,spec,model=None,trees=None):
    """FP32 preprocessed BCHW and true, unpadded image bounds, in detector coordinates."""
    pred=detector(inputs)
    obs,_=collect(inputs,pred,window)
    return predict({k:v.cpu().numpy() for k,v in obs.items()},spec,model,trees)
