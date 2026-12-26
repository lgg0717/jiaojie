"""Write numeric checkpoints in the new layout, retaining original initialization provenance."""
from scripts.steel_v2 import common as C,fit as T
import sys,numpy as np,shutil
from pathlib import Path

STORE=C.RUN/"bundles"
OUT=C.OUT/"bundles"
def tag(ds,seed,version,role="best"):
    assert ds in T.DS and seed in C.SEEDS and version in ("flat","rare") and role in ("best","last")
    assert version=="flat" or ds=="gc10"
    return f"{version}_{ds}_s{seed}_{role}"
def checkpoint(ds,seed,version,role):
    tag(ds,seed,version,role)
    return C.R/(f"steel_v2_gc10_rare_s{seed}" if version=="rare" else
        (f"xr_neu_flat_s{seed}" if ds=="neu" else f"flat_gc10_recovery_s{seed}"))
def folder(ds,seed,version,role="best"):
    return STORE/tag(ds,seed,version,role)

def pack(ds,seed,version,role="best"):
    from models.steel_v2.runtime import RECIPE,metadata,parameters
    d=folder(ds,seed,version,role)
    p=checkpoint(ds,seed,version,role)
    model=p/f"weights/{role}.pt"
    receipt=C.load(p/"record.json")
    assert receipt["status"]=="completed" and receipt[role+"_sha256"]==C.sha(model)
    full=T.path(ds,None)
    tree=full/"hit.npz"
    assert C.sha(tree)==C.load(full/"fit.json")["trees"]["hit"] and T.config()==RECIPE
    d.mkdir(exist_ok=True,parents=True)
    if not (d/"trees.npz").is_file(): shutil.copyfile(tree,d/"trees.npz")
    assert C.sha(tree)==C.sha(d/"trees.npz")
    data=d/"detector.npz"
    if version=="flat" and role=="best":
        src=C.R/f"contour_packages/{ds}_s{seed}_best"
        meta=C.load(src/"manifest.json")
        assert meta["inputs"][model.relative_to(C.ROOT).as_posix()]==C.sha(model)
        assert meta["names"]==C.NAMES[ds]
        epoch=meta["epoch"]
        if not data.exists():shutil.copyfile(src/"detector.npz",data)
        assert C.sha(data)==C.sha(src/"detector.npz")==meta["files"]["detector.npz"]
    else:
        from ultralytics.nn.tasks import load_checkpoint
        import torch
        epoch=receipt["selection"] if role=="best" else 60
        net,_=load_checkpoint(model,device="cpu",fuse=False)
        assert net.model[-1].dfl.mode=="span" and net.yaml["steel_architecture"]=="section"
        state={}
        for name,t in net.state_dict().items():
            if t.is_floating_point() and torch.equal(t,t.half().float()):t=t.half()
            state[name]=t.cpu().numpy()
        C.save_np(data,**state)
        with np.load(data,allow_pickle=False) as src:
            for name,t in net.state_dict().items():np.testing.assert_array_equal(src[name],t.cpu().numpy())
    m=dict(format=2,dataset=ds,seed=seed,version=version,role=role,epoch=epoch,names=C.NAMES[ds],config=RECIPE,
           files={k:C.sha(d/k) for k in ["detector.npz","trees.npz"]},source=C.sha(model),tree_source=C.sha(full/"fit.json"),
           formula=C.sha(T.LOCK))
    C.save(d/"manifest.json",m)
    assert metadata(d)==m
    parameters(d)
    C.save(OUT/(d.name+".json"),dict(inputs=C.hashes([p/"record.json",model,tree,full/"fit.json"]),
           manifest=C.sha(d/"manifest.json"),bytes=sum((d/k).stat().st_size for k in m["files"]),config=RECIPE))
    print(d.name,epoch,C.sha(d/"manifest.json"),flush=True)

if __name__=="__main__":
    C.guard()
    T.checked()
    version=sys.argv[1]
    for ds in sys.argv[2:] or T.DS:
        for s in C.SEEDS:
            for role in ("best","last"):pack(ds,s,version,role)
