"""Local numerical export. Device benchmarks use a separate unlabeled set of training images."""
from scripts.steel_v2 import common as C
from pathlib import Path
import numpy as np,sys,zipfile,hashlib,io
from models.steel_v3 import engine as E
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

def samples(ds):
    ns=sorted(C.load(C.FOLDS[ds])["images"])
    order=np.random.default_rng(20261228).permutation(ns)[:WARM+COUNT].tolist()
    assert len(order)==len(set(order))==168
    src=C.ROOT/"data"/ds/"images/train"
    files=[src/n for n in order]
    assert all(f.resolve().parent==src and f.suffix.lower()==".jpg" for f in files)
    dst=INPUT/f"{ds}.zip"
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.is_file():
        with zipfile.ZipFile(dst,"x") as z:
            for j,p in enumerate(files):
                z.writestr(zipfile.ZipInfo(f"{j:03d}.jpg"),p.read_bytes())
    with zipfile.ZipFile(dst) as z:
        assert len(z.infolist())==len(files)
        for j,p in enumerate(files):assert C.sha(p)==hashlib.sha256(z.read(f"{j:03d}.jpg")).hexdigest()
    C.save(OUT/f"{ds}_input.json",dict(train_only=True,seed=20261228,warmup=WARM,measured=COUNT,
            order=order,files=C.hashes(files+[C.FOLDS[ds]]),archive=dst,sha256=C.sha(dst),bytes=dst.stat().st_size))
    return C.sha(dst)
def r0(ds,s,dest):
    origin=C.R/f"{ds}_r0_s{s}"
    weight=origin/"weights/best.pt"
    assert C.load(origin/"record.json")["best_sha256"]==C.sha(weight)
    net,ck=load_checkpoint(weight,device="cpu",fuse=False)
    assert net.model[-1].nc==len(C.NAMES[ds]) and net.yaml["steel_architecture"]=="r0"
    state={}
    for name,q in net.state_dict().items():
        if q.is_floating_point() and torch.equal(q,q.half().float()):q=q.half()
        state[name]=q.cpu().numpy()
    C.save_np(dest,**state)
    other=E.new_model(len(C.NAMES[ds]),False)
    E.load_numeric(dest,other)
    for k,val in net.state_dict().items():torch.testing.assert_close(val,other.state_dict()[k],rtol=0,atol=0)
    return C.sha(weight)
def pack(ds,include):
    assert ds in C.NAMES and include in ("base","paired")
    sample=samples(ds)
    for s in C.SEEDS:
        root=DEST/include/f"{ds}_s{s}"
        folder=C.R/f"steel_unified/bundles/{ds}_s{s}"
        manifest=C.load(folder/"manifest.json")
        assert manifest["dataset"]==ds and manifest["seed"]==s and manifest["names"]==C.NAMES[ds]
        assert manifest["lock"]==C.sha(C.ROOT/"reports/steel_unified/study_lock.json")
        items=["detector.npz","trees.npz","axis.npz"]
        for q in items:
            assert C.sha(folder/q)==manifest["files"][q]
            once(root/q,(folder/q).read_bytes())
        variants=["r0","student","unified"]
        source=dict(student=manifest["source"],unified=C.sha(folder/"manifest.json"))
        source["r0"]=r0(ds,s,root/"r0.npz")
        items.append("r0.npz")
        if include=="paired":
            from scripts.steel_v3 import pair_fit as T
            formal=C.load(T.OUT/ds/"formal.json")
            assert formal["decision"]["accepted"] and formal["train"]==C.sha(T.LOCK)
            T.restore(ds,None,s,"paired","cpu")
            path=T.folder(ds,None,s)/"paired.npz"
            source["paired"]=C.sha(path)
            once(root/"paired.npz",path.read_bytes())
            items.append("paired.npz");variants.append("paired")
        C.save(root/"manifest.json",dict(format="device-1",seed=s,dataset=ds,names=C.NAMES[ds],
            variants=variants,source=source,weights={q:C.sha(root/q) for q in items},input_checksum=sample))
        print(ds,s,variants,root.name,flush=True)
if __name__=="__main__":
    C.guard();torch.set_num_threads(2)
    pack(*sys.argv[1:])
