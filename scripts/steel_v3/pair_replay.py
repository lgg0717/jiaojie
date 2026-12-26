"""Match archived cuDNN policy without changing a locked trainer or scoring rule."""
from scripts.steel_v3 import pair_fit as T,pair_screen as H
from scripts.steel_v3.precision_probe import flags
from scripts.steel_v3.pair_fit import C,LOCK,OUT
from pathlib import Path
import sys,torch
ADAPTER=OUT/"replay_lock.json"

def init():
    T.init()
    torch.backends.cudnn.allow_tf32=True
    record=C.load(OUT/"backend.json")
    C.check(record["files"])
    same=[t for t in record["replay"] if t["flags"]==flags()]
    assert len(same)==1 and same[0]["equal"]==8
    if ADAPTER.exists():
        a=C.load(ADAPTER)
        C.check(a["files"])
        assert a["flags"]==flags() and a["train"]==C.sha(LOCK)
def lock():
    assert not (T.RUN/"neu/outer").exists() and not (OUT/"neu/screen.json").exists()
    C.lock(ADAPTER,[LOCK,Path(__file__),Path(H.__file__),OUT/"backend.json",OUT/"后端对齐.md",
        C.ROOT/"scripts/steel_v3/precision_probe.py"],flags=flags(),train=C.sha(LOCK),strict=True)
if __name__=="__main__":
    init()
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1] in ("run","check"):
        assert ADAPTER.exists()
        H.run(sys.argv[2],sys.argv[1]=="check")
    else:raise ValueError(sys.argv[1])
