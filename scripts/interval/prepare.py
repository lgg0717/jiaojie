"""Prepare a calibrated factorization on the same seed."""
import argparse
from copy import deepcopy
from time import perf_counter
from pathlib import Path
import numpy as np
from models.peer.network import new_model,verify_model,convert
from models.section.filters import torch,eligible
from models.regression import make_criterion
from scripts.interval.gate import ROOT,RUNS,LOCK,PASSES,bank,identity,reference,now,read_json,digest,status,arm
from scripts.section.sampling import setup,patches,read_images,sample_set
from scripts.subspace.diagnose import BASE,profile_model
from scripts.edge_init import pretrained,state_hash
from scripts.train import write_json
from ultralytics.utils import DEFAULT_CFG


from scripts.peer.prepare import compute as standard,generic


compute=standard


def sibling_name(ds,v,s):
    if v in ("plain","along"):
        return f"iv_{ds}_joint_s{s}"
    if v=="basic":
        return f"iv_{ds}_ordinary_s{s}"
    return None


def load_initial(n):
    ds,v,s=identity(n)
    rule=arm(n)
    folder=bank(n)
    meta=read_json(folder/"summary.json")
    assert meta["name"]==n and meta["lock"]==digest(LOCK)
    assert meta["compact"]==(rule["compression"]=="depthwise") and meta["mode"]==rule["compression"]
    assert meta["parent"]=="runs/"+reference(ds,rule["parent"],s)+"/weights/last.pt"
    assert digest(ROOT/meta["parent"])==meta["parent_sha256"]
    assert meta["ops"]>0 and meta["sibling"]==sibling_name(ds,v,s)
    if meta["compact"]:
        assert digest(folder/"moments.npz")==meta["moments"]
    if meta["sibling"] is not None:
        other=read_json(bank(meta["sibling"])/"summary.json")
        assert all(other[k]==meta[k] for k in ("ops","initial_state_sha256","parent_sha256","parameters"))
    file=folder/"initial.pt"
    assert digest(file)==meta["file_sha256"]
    return file,meta


def prepare(n):
    assert status()["next_run"]==n
    ds,v,s=identity(n)
    rule=arm(n)
    work=bank(n)
    assert not work.exists()
    start=perf_counter()
    began=now()
    print(began,"preparing",n,"from",rule["parent"],flush=True)
    sibling=sibling_name(ds,v,s)
    if sibling is not None:
        file,meta=load_initial(sibling)
        params=torch.load(file,map_location="cpu",weights_only=True)
        stats=generic(bank(sibling)/"moments.npz")
        meta["sibling"]=sibling
    else:
        params,meta,stats=compute(ds,s,rule)
        meta["sibling"]=None
    work.mkdir(parents=True,exist_ok=False)
    path=work/"initial.pt"
    torch.save(params,path)
    if stats:
        np.savez_compressed(work/"moments.npz",**{key+"/full":data["full"].numpy() for key,data in stats.items()})
        meta["moments"]=digest(work/"moments.npz")
    reloaded=torch.load(path,map_location="cpu",weights_only=True)
    assert reloaded.keys()==params.keys() and all(torch.equal(x,reloaded[k]) for k,x in params.items())
    meta.update(name=n,lock=digest(LOCK),file_sha256=digest(path),started=began,finished=now(),elapsed_s=perf_counter()-start)
    write_json(work/"summary.json",meta)
    assert load_initial(n)[1]==meta
    print(now(),n,"initialized",meta["parameters"],meta["initial_state_sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=PASSES)
    prepare(p.parse_args().name)
