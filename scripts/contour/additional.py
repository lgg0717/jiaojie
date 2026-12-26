"""Optional fixed tree or residual adaptation for a registered full-training readout."""
from pathlib import Path
import sys
import numpy as np
from scripts.contour import axis_fit
from scripts.crossfit import bank,screen,folds,fusion
from scripts.status import ROOT,RUNS,digest,read_json
from scripts.train import timestamp
from models.contour import forest,tabular

DEST=RUNS/"contour_fit"
OUT=axis_fit.OUT
LOCK=OUT/"auxiliary_lock.json"


def sources():
    files=[Path(__file__),Path(bank.__file__),Path(screen.__file__),Path(fusion.__file__),
           Path(forest.__file__),Path(tabular.__file__),Path(fusion.fusion.__file__),
           OUT/"priors.json",OUT/"附加拟合预设.md",screen.OUT/"pooled.json",
           folds.OUT/"transverse_diagnostic_lock.json",folds.OUT/"screen_lock.json"]
    for k in range(3):
        for view in screen.VIEWS:
            files.extend([screen.CACHE/f"f{k}_{view}"/name for name in ("features.json","evidence.npz")])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def save(destination,items):
    assert destination.resolve().is_relative_to(DEST)
    if destination.is_file():
        with np.load(destination,allow_pickle=False) as f:
            assert set(f)==set(items)
            for k,v in items.items(): np.testing.assert_array_equal(v,f[k])
    else:
        with destination.open("xb") as f:
            np.savez(f,**items)
    return (destination.relative_to(ROOT).as_posix(),digest(destination))


def run():
    assert not (OUT/"study_lock.json").exists()
    plan=read_json(LOCK)
    assert plan["sources"]==sources() and plan["seeds"]==list(axis_fit.SEEDS)
    modes=plan["modes"]
    axis_fit.complete()
    DEST.mkdir(exist_ok=True,parents=True)
    all_data={(k,v):screen.unpack(k,v) for k in range(3) for v in screen.VIEWS}
    files=[]
    for mode in modes:
        if mode in ("tree","candidate"):
            g,t=screen.fitdata(all_data,-1)
            model=tabular.fit(g,t,photo=mode=="tree")
            arrays=forest.bundle({name:model[name] for name in ("box","score")})
            for key in ("box","score"):forest.validate(forest.read(arrays,key))
            files.append(save(DEST/(mode+".npz"),arrays))
            del g,t
        elif mode in ("aligned","transposed","blind"):
            for seed in axis_fit.SEEDS:
                m,r=axis_fit.load(seed,mode)
                arrays=fusion.fit_joint(fusion.inputs(all_data,m,mode))
                files.append(save(DEST/f"fusion_{mode}_s{seed}.npz",arrays))
                print(timestamp(),mode,seed,files[-1],flush=True)
        elif mode=="adapt":
            g,t=screen.fitdata(all_data,-1)
            for kind in bank.at.METHODS:
                for seed in axis_fit.SEEDS:
                    m,r=axis_fit.load(seed,kind)
                    m,loss=bank.at.fit(bank.ax.training(g,t,kind),epochs=7,model=m,lr=.001)
                    files.append(save(DEST/f"adapt_{kind}_s{seed}.npz",{k:v.detach().numpy() for k,v in m.state_dict().items()}))
                    print(timestamp(),kind,seed,loss,flush=True)
            del g,t
        else: raise ValueError(mode)
    folds.put(OUT/"fitted.json",dict(files=dict(files),plan=digest(LOCK)))
    print("saved",len(files),flush=True)


if __name__=="__main__":
    bank.at.ready()
    if sys.argv[1]=="lock":
        assert not LOCK.exists() and not DEST.exists() and not (OUT/"study_lock.json").exists()
        assert len(sys.argv)>2 and len(set(sys.argv[2:]))==len(sys.argv[2:])
        assert all(v in ("tree","candidate","aligned","transposed","blind","adapt") for v in sys.argv[2:])
        folds.put(LOCK,dict(modes=sys.argv[2:],sources=sources(),created=timestamp(),seeds=axis_fit.SEEDS))
        print(digest(LOCK))
    elif sys.argv[1:]==["fit"]: run()
    else: raise SystemExit("expected lock or fit")
