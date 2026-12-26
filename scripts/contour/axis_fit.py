"""Fixed-seed calibration on NEU train. Never reads development validation frames or their scores."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts.crossfit import axis_train as at,perturb,folds
from scripts.status import ROOT,RUNS,read_json,digest
from scripts.train import torch,timestamp
from scripts.contour import budget
from models.contour import axis

SEEDS=(42,43,44)
OUT=ROOT/"reports/contour"
LOCK=OUT/"prior_lock.json"
BANK=RUNS/"contour_priors"


def sources():
    paths=[Path(__file__),Path(budget.__file__),ROOT/"models/contour/transverse.py",ROOT/"models/contour/evidence.py",
           ROOT/"scripts/crossfit/axis_train.py",ROOT/"scripts/crossfit/perturb.py",ROOT/"scripts/crossfit/folds.py",
           ROOT/"scripts/crossfit/samples.py",ROOT/"scripts/crossfit/transverse.py",folds.OUT/"transverse_diagnostic_lock.json",
           folds.LOCK,ROOT/"configs/contour/priors.yaml",OUT/"标定预设.md"]
    return dict(at.files(),**{str(p.relative_to(ROOT).as_posix()):digest(p) for p in paths})


def check():
    import yaml
    cfg=yaml.safe_load((ROOT/"configs/contour/priors.yaml").read_text("utf8"))
    assert cfg==dict(dataset="neu",split="train",initializations=list(SEEDS),views=list(at.METHODS),device="cpu",
                     noise_seed=20261224,noise_sd=.1,noise_clip=.25,perturbations=6,hidden_trials=False,
                     epochs=15,lr=.003,batch=256,optimizer="AdamW",checkpoint="last",test_access=False)
    folds.verify()
    return cfg


def verify():
    plan=read_json(LOCK)
    assert plan["files"]==sources() and plan["config"]==check()
    return plan


def directory(seed,kind):
    assert seed in SEEDS and kind in at.METHODS
    return BANK/f"{kind}_s{seed}"


def load(seed,kind):
    p=directory(seed,kind)
    r=read_json(p/"receipt.json")
    assert r["lock"]==digest(LOCK) and r["seed"]==seed and r["kind"]==kind
    assert r["epoch"]==15 and len(r["loss"])==15 and r["count"]==18108
    assert digest(p/"last.npz")==r["sha256"] and np.isfinite(r["loss"]).all()
    model=axis.AxisEstimator()
    with np.load(p/"last.npz",allow_pickle=False) as src:
        model.load_state_dict({n:torch.from_numpy(v) for n,v in src.items()},strict=True)
    assert all(t.isfinite().all() for t in model.state_dict().values())
    assert r["budget"]==budget.validate(budget.extra(model))
    return model.eval(),r


def train(x,kind,seed):
    p=directory(seed,kind)
    if (p/"receipt.json").exists():
        return load(seed,kind)[1]
    p.mkdir(parents=True,exist_ok=False)
    start=timestamp()
    z=at.synthetic(x,np.ones(len(x["box"]),bool),kind)
    assert len(z[0])==18108
    with patch.object(at,"SEED",seed):
        model,loss=at.fit(z)
    with (p/"last.npz").open("xb") as f:
        np.savez(f,**{k:t.detach().numpy() for k,t in model.state_dict().items()})
    a=budget.validate(budget.extra(model))
    r=dict(lock=digest(LOCK),seed=seed,kind=kind,epoch=15,count=len(z[0]),loss=loss,
           sha256=digest(p/"last.npz"),started=start,finished=timestamp(),budget=a)
    folds.put(p/"receipt.json",r)
    other,_=load(seed,kind)
    with torch.inference_mode():
        torch.testing.assert_close(model(*(v[:128] for v in z[:3])),other(*(v[:128] for v in z[:3])),atol=0,rtol=0)
    print(timestamp(),kind,seed,round(loss[-1],6),r["sha256"],flush=True)
    return r


def fit_all():
    verify()
    x=perturb.examples()
    assert len(x["box"])==18108
    for kind in at.METHODS:
        for seed in SEEDS:
            train(x,kind,seed)
    complete()


def complete():
    verify()
    result={}
    for kind in at.METHODS:
        for seed in SEEDS:
            m,r=load(seed,kind)
            result[f"{kind}_s{seed}"]=dict(receipt=digest(directory(seed,kind)/"receipt.json"),sha=r["sha256"])
    assert len({v["sha"] for v in result.values()})==9
    folds.put(OUT/"priors.json",dict(lock=digest(LOCK),models=result))
    print("verified priors",digest(OUT/"priors.json"),flush=True)


if __name__=="__main__":
    at.ready()
    action=sys.argv[1]
    if action=="lock":
        assert not LOCK.exists() and not BANK.exists() and not (RUNS/"contour_source").exists()
        folds.put(LOCK,dict(files=sources(),config=check(),time=timestamp()))
        print(digest(LOCK),flush=True)
    elif action=="fit":
        fit_all()
    elif action=="verify":
        complete()
    else: raise SystemExit("lock, fit or verify")
