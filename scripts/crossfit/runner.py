"""Replay with a read-only logging adapter for the installed loss dictionary, no optimizer changes."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import subprocess
from scripts.crossfit import trial, folds
from scripts.status import ROOT, RUNS, digest, read_json
from scripts.train import timestamp,torch

FIX = folds.OUT / "logging_adapter.json"
OLD = RUNS / "cf_interrupt_20261223_0019/cf_neu_fold0"
original = trial.progress


def report_losses(t):
    values = t.tloss
    if isinstance(values,dict):
        assert len(values)>0
        values = torch.stack([v.detach().reshape(()) for v in values.values()])
    # Only the detached logging view of loss values differs. Trainer state is never reassigned.
    original(SimpleNamespace(train_loader=t.train_loader,tloss=values,epoch=t.epoch,save_dir=t.save_dir))


def signature():
    files = [folds.LOCK,Path(trial.__file__),Path(__file__),ROOT/".venv/Lib/site-packages/ultralytics/engine/trainer.py",
             OLD/"membership.json",OLD/"transfer.json",OLD/"record.json",OLD/"args.yaml",RUNS/"cf_series.err",RUNS/"cf_series.log"]
    assert read_json(OLD/"record.json")["status"]=="interrupted"
    assert not (OLD/"results.csv").exists() and not list((OLD/"weights").glob("*.pt"))
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def verify():
    assert read_json(FIX)["files"]==signature()
    return folds.verify()


def audit(k, table):
    r = trial.reviewed(k,table)
    p = trial.directory(k)
    if k==0:
        assert read_json(OLD/"transfer.json")==read_json(p/"transfer.json")
        assert read_json(OLD/"membership.json")==read_json(p/"membership.json")
        assert read_json(OLD/"record.json")["spec"]==r["spec"]
    folds.put(folds.OUT/f"train{k}.json",dict(adapter=digest(FIX),record=digest(p/"record.json"),
              lock=digest(folds.LOCK),weight=r["last"],fold=k,seed=r["spec"]["seed"],
              updates=r["updates"],seconds=r["seconds"],epoch=r["epochs"],files=r["files"]))
    print("verified",k,r["last"],flush=True)


def main():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    action = sys.argv[1]
    if action=="lock":
        assert not FIX.exists() and not any(trial.directory(k).exists() for k in range(3))
        folds.verify()
        probe = SimpleNamespace(tloss={"a":torch.tensor(0.25),"b":torch.tensor(0.5)},
                                train_loader=range(54),save_dir=OLD,epoch=0)
        report_losses(probe)
        assert isinstance(probe.tloss,dict)
        folds.put(FIX,dict(files=signature(),created=timestamp(),changes="read-only progress callback only",
                           interrupted_epoch=1,complete_epochs_saved=0,discarded=True))
        print(digest(FIX),flush=True)
    elif action=="train":
        k = int(sys.argv[2])
        table = verify()
        with patch.object(trial,"progress",report_losses):
            trial.run(k)
        audit(k,table)
    else:
        assert action in ("series","verify")
        table=verify()
        for k in range(3):
            if action=="series" and not trial.directory(k).exists():
                subprocess.run([sys.executable,"-B","-u","-m","scripts.crossfit.runner","train",str(k)],check=True)
            audit(k,table)


if __name__=="__main__":
    main()
