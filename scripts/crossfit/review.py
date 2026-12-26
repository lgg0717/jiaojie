"""Verify data provenance, produce training-only candidates, then run the signed diagnostics serially."""
from pathlib import Path
from scripts.status import ROOT,RUNS,read_json,digest,history
from scripts.crossfit.folds import OUT,put,verify
from datetime import datetime
import subprocess
import sys
import os


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def check():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    q=read_json(OUT/"screen_lock.json")
    assert not q["formal"] and not q["candidates_read"] and q["data"]=="train"
    for p,h in q["files"].items():
        assert digest(ROOT/p)==h,p
    verify()
    seen=[]
    for i in range(3):
        path=RUNS/f"cf_neu_fold{i}"
        meta=read_json(path/"record.json")
        assert meta["status"]=="completed" and meta["epochs"]==100 and meta["fold"]==i
        assert meta["spec"]["seed"]==912+i and not meta["spec"]["val"]
        assert meta["last"]==digest(path/"weights/last.pt")
        assert len(history(path))==100 and not (path/"weights/best.pt").exists()
        seen.extend(read_json(path/"membership.json")["held"])
    assert len(set(seen))==len(seen)==1296


def go(name,*args):
    print(now(),name,*args,flush=True)
    subprocess.run([sys.executable,"-B","-u","-m","scripts.crossfit."+name,*args],check=True,
                   env={**os.environ,"PYTHONUTF8":"1","PYTHONDONTWRITEBYTECODE":"1"})


def run():
    check()
    if not (OUT/"all_training_checked.json").exists():
        go("runner","verify")
        put(OUT/"all_training_checked.json",dict(adapter=digest(OUT/"logging_adapter.json"),
            signatures=[digest(OUT/f"train{k}.json") for k in range(3)],checked=now()))
    go("capture","run")
    go("capture","verify")
    go("screen","pack","0","1","2")
    for name,arg,dest in [("diagnosis",[],"geometry"),("screen",[],"screen"),("bank",["run"],"axis_screen"),
                          ("fusion",[],"fusion")]:
        p=OUT/f"diagnostics/{dest}.json"
        if not p.exists(): go(name,*arg)
        assert read_json(p)["features"]["scripts/crossfit/screen.py"]==digest(ROOT/"scripts/crossfit/screen.py")
        print(now(),dest,digest(p),flush=True)
    check()
    print(now(),"PASS",flush=True)


if __name__=="__main__":
    run()
