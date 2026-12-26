"""Backend adapter for formal D3 replay. Keeps the failed strict run archived."""
from scripts.steel_v3 import gain_fit as T,gain_formal as F
from scripts.steel_v3.gain_fit import C,OUT,LOCK,RUN
from pathlib import Path
import sys,torch
REPLAY=OUT/"replay_lock4.json"
def flags():
    return dict(deterministic=torch.are_deterministic_algorithms_enabled(),cudnn=torch.backends.cudnn.allow_tf32,
        matmul=torch.backends.cuda.matmul.allow_tf32,benchmark=torch.backends.cudnn.benchmark)
def init():
    T.init();torch.backends.cudnn.allow_tf32=True
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.benchmark is False
def lock():
    C.lock(REPLAY,[LOCK,Path(__file__),Path(F.__file__),Path(T.__file__),Path(T.M.__file__),
        C.ROOT/"scripts/steel_v3/precision_probe.py",C.ROOT/"reports/steel_v3/parity/backend.json"],
        dataset="neu",precision_flags=flags(),train=C.sha(LOCK),cost=T.P.estimate("neu"),batch=8,
        precision="FP32",development_only=True)
def run(ds,verify):
    assert REPLAY.exists()
    doc=C.load(REPLAY);C.check(doc["files"])
    assert doc["train"]==C.sha(LOCK) and doc["precision_flags"]==flags()
    old=F.lockfile;F.lockfile=lambda x:REPLAY
    try:F.formal(ds,verify)
    finally:F.lockfile=old
if __name__=="__main__":
    init()
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1] in ("run","verify"):run(sys.argv[2],sys.argv[1]=="verify")
    else:raise ValueError(sys.argv[1])
