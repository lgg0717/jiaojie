"""Initial agreement: add zero-weight mixing of two agreed directional contrasts."""
import torch
from scripts.transverse.prepare import load_initial as previous,state_hash,new_model,verify_model as old_check
from scripts.cosection.gate import ROOT,LOCK,RUNS,identity,bank,digest,read_json,REPORT
from models.cosection.detail import Local,LEVELS,attach,KINDS,EXTRA_PARAMETERS,EXTRA_COST,POINTWISE

def verify_model(net,nc,compact):
    assert compact
    if net.yaml["steel_architecture"]=="section":return old_check(net,nc,compact)
    assert net.yaml["steel_architecture"]=="cosection" and net.yaml['detail'] in KINDS
    assert len(net.model)==24 and net.model[-1].f==[16,19,22]
    h=net.model[-1]
    assert h.nc==nc and h.reg_max==16 and list(h.stride.tolist())==[8.,16.,32.]
    assert sum(isinstance(m,Local)for m in net.modules())==2 and len(net.yaml['spatial_decomposition'])==27
    for j,n in zip(LEVELS,(64,128)):
        z,p=net.model[j]
        assert z.kind==net.yaml['detail'] and z.depth.groups==n and z.depth.out_channels==4*n
        assert p.conv.in_channels==6*n and p.conv.out_channels==n
    assert not any(hasattr(a,"teacher") or a._forward_hooks for a in net.modules())
    return sum(p.numel() for p in net.parameters())

def plain(n):
    ds,v,s=identity(n)
    path,meta=previous(f"tv_{ds}_ordinary_s{s}")
    assert path==bank(n)/"initial.pt"
    proof=read_json(RUNS/f"tv_{ds}_ordinary_s{s}/transverse_audit.json")
    for f in (path,bank(n)/"summary.json",bank(n)/"moments.npz"):
        assert digest(f)==proof["files"][f.relative_to(ROOT).as_posix()]
    assert meta["compact"] and meta['parent']==f"runs/{ds}_r0_s{s}/weights/best.pt"
    return path,{**meta,'base_hash':meta['initial_state_sha256'],
        'parameters':meta['parameters']+EXTRA_PARAMETERS*(v!='off'),
        'ops':meta['ops']+51200+(POINTWISE+EXTRA_COST)*(v!='off'),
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
    v=meta['design']
    if v!='off':
        attach(net,v)
        for j,c in zip(LEVELS,(64,128)):
            assert torch.count_nonzero(net.model[j][1].conv.weight[:,4*c:])==0
    if not prerequisite:meta['initial_state_sha256']=state_hash(net)
    assert state_hash(net)==meta['initial_state_sha256'] and verify_model(net,nc,True)==meta["parameters"]
    return net,file,meta
