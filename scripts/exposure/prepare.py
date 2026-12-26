"""Use the bit-identical existing initial tensors. Never recalibrate or select a new teacher."""
from scripts.exposure.gate import ROOT,LOCK,RUNS,bank,identity,read_json,digest
from scripts.transverse.prepare import load_initial as prior,state_hash

def load_initial(n):
    ds,v,s=identity(n)
    k=f"tv_{ds}_ordinary_s{s}"
    file,meta=prior(k)
    assert file==bank(n)/"initial.pt"
    old=read_json(LOCK)
    assert meta["lock"]==old["previous"] and meta["compact"]
    proof=read_json(RUNS/k/"transverse_audit.json")
    for f in (file,bank(n)/"summary.json",bank(n)/"moments.npz"):
        assert proof["files"][f.relative_to(ROOT).as_posix()]==digest(f)
    assert meta["parent"]==f"runs/{ds}_r0_s{s}/weights/best.pt"
    assert meta["ops"] in (4788940800,4793241600)
    return file,{**meta,"ops":meta["ops"]+51200}
