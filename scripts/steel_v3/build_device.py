"""Local numerical export. Device benchmarks use a separate unlabeled set of training images."""
from scripts.steel_v2 import common as C
from pathlib import Path
import numpy as np,sys,zipfile,hashlib,io
from models.steel_v3 import deploy as E
import torch
from ultralytics.nn.tasks import load_checkpoint

DEST=E.BUNDLES
OUT=C.ROOT/"reports/steel_v3/devices"
WARM=24
COUNT=144
INPUT=C.R/"steel_v3/hardware_inputs"

def once(dst,data):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.is_file():
        with dst.open("xb") as t:t.write(data)
    assert dst.read_bytes()==data

def materialize(ds,version):
    assert ds in C.NAMES and version=="gain"
    from scripts.steel_v3 import gain_fit as T,gain_formal as F
    formal=C.load(T.OUT/ds/"formal.json")
    assert formal["decision"]["accepted"] and formal["train"]==C.sha(T.LOCK)
    C.check(formal["files"])
    C.check(C.load(F.OUT/ds/"development_lock2.json")["files"])
    C.check(C.load(T.OUT/ds/"best.json")["files"])
    ds_input=C.load(OUT/f"{ds}_input.json")
    C.check(ds_input["files"])
    for s in C.SEEDS:
        origin=DEST/"base"/f"{ds}_s{s}"
        root=DEST/version/f"{ds}_s{s}"
        meta=E.archive(origin)
        assert meta["seed"]==s and meta["dataset"]==ds and meta["names"]==C.NAMES[ds]
        assert meta["input_checksum"]==ds_input["sha256"]==C.sha(INPUT/f"{ds}.zip")
        for name,h in meta["weights"].items():
            once(root/name,(origin/name).read_bytes())
        model=T.restore(ds,None,s,version,"cpu")
        path=T.folder(ds,None,s)/(version+".npz")
        once(root/path.name,path.read_bytes())
        meta["weights"][path.name]=C.sha(path)
        meta["source"][version]=C.sha(path)
        meta["variants"].append(version)
        meta["lock"]=formal["lock"]
        C.save(root/"manifest.json",meta)
        assert E.archive(root)==meta
        print(ds,s,meta["variants"],C.sha(root/"manifest.json"),flush=True)

if __name__=="__main__":
    C.guard();torch.set_num_threads(2)
    materialize(*sys.argv[1:])
