"""Separate prespecified training-signal inspection. It never opens validation images or scores."""
import json,argparse
from pathlib import Path
from scripts.phase.gate import ROOT,RUNS,SEEDS,DATA,digest,now,read_json

REPORT=ROOT/"reports/interval"
LOCK=REPORT/"signal_lock.json"
EPOCHS=(50,90,91,100)
PROGRAMS=("scripts/interval/__init__.py","models/interval/__init__.py","models/interval/geometry.py",
          "scripts/interval/seal.py","reports/interval/梯度检查预设.md","models/regression.py","scripts/trace_train.py",
          "scripts/dispersion/observe.py","reports/dispersion/inspection_lock.json","reports/dispersion/inspection.json")
MATCHES=("utils/metrics.py","utils/loss.py","utils/tal.py")


def logs(ds,s,e):
    assert ds in DATA and s in SEEDS and e in EPOCHS
    return RUNS/f"{ds}_fullspan_s{s}/assignment/epoch{e:03d}.npz"


def proposal(ds,s):
    assert ds in DATA and s in SEEDS
    return RUNS/f"dispersion/inspection/{ds}_fullspan_s{s}.npz"


def signature():
    files={k:digest(ROOT/k) for k in PROGRAMS}
    raw=read_json(ROOT/"reports/dispersion/inspection.json")["records"]
    for ds in DATA:
        for s in SEEDS:
            f=proposal(ds,s)
            rel=f.relative_to(ROOT).as_posix()
            files[rel]=digest(f)
            assert raw[rel]["sha256"]==files[rel]
            for e in EPOCHS:
                f=logs(ds,s,e)
                files[f.relative_to(ROOT).as_posix()]=digest(f)
    return files


def dependencies():
    import ultralytics
    return {k:digest(Path(ultralytics.__file__).parent/k) for k in MATCHES}


def inspect():
    meta=read_json(LOCK)
    assert meta["files"]==signature() and meta["ultralytics"]==dependencies()
    assert meta["draws"]==5000 and meta["seed"]==20261218 and meta["epochs"]==list(EPOCHS)
    return meta


def freeze():
    assert not LOCK.exists()
    info=dict(created=now(),files=signature(),ultralytics=dependencies(),draws=5000,seed=20261218,epochs=EPOCHS)
    with LOCK.open("x",encoding="utf-8") as fp:
        json.dump(info,fp,ensure_ascii=False,indent=2)
    print(info["created"],digest(LOCK),len(info["files"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("lock","verify"))
    if p.parse_args().mode=="lock":
        freeze()
    else:
        print(inspect()["created"],digest(LOCK))
