"""Identical original student tensors for all three coordinate maps."""
import torch
from scripts.transverse.prepare import load_initial as previous,state_hash,new_model,verify_model
from scripts.bandwidth.gate import ROOT,LOCK,RUNS,identity,bank,digest,read_json,REPORT
from models.bandwidth.codec import EXTRA_COST

def plain(n):
    ds,v,s=identity(n)
    path,meta=previous(f"tv_{ds}_ordinary_s{s}")
    assert path==bank(n)/"initial.pt"
    proof=read_json(RUNS/f"tv_{ds}_ordinary_s{s}/transverse_audit.json")
    for f in (path,bank(n)/"summary.json",bank(n)/"moments.npz"):
        assert digest(f)==proof["files"][f.relative_to(ROOT).as_posix()]
    assert meta["compact"] and meta['parent']==f"runs/{ds}_r0_s{s}/weights/best.pt"
    return path,{**meta,'base_hash':meta['initial_state_sha256'],
        'parameters':meta['parameters'],
        'ops':meta['ops']+51200+EXTRA_COST*(v!='span'),
        'extra':0.,'design':v}

def load_initial(n):
    path,meta=plain(n)
    assert meta["lock"]==read_json(LOCK)["previous"]
    meta['initial_state_sha256']=read_json(REPORT/"preflight.json")["states"][n]["initial"]
    return path,meta

def restored(n,nc,prerequisite=True):
    file,meta=load_initial(n)if prerequisite else plain(n)
    net=new_model(nc,True)
    net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True),strict=True)
    assert state_hash(net)==meta['base_hash']
    assert state_hash(net)==meta['initial_state_sha256'] and verify_model(net,nc,True)==meta["parameters"]
    return net,file,meta
