"""Prepare standard depthwise auxiliary or intact controls on a fixed set of training images."""
import argparse
from copy import deepcopy
from time import perf_counter
from pathlib import Path
import numpy as np
from models.peer.network import new_model,verify_model,convert
from models.section.filters import torch,eligible
from models.regression import make_criterion
from scripts.peer.gate import ROOT,RUNS,LOCK,PASSES,bank,identity,reference,now,read_json,digest,status,arm
from scripts.section.sampling import setup,patches,read_images,sample_set
from scripts.subspace.diagnose import BASE,profile_model
from scripts.edge_init import pretrained,state_hash
from scripts.train import write_json
from ultralytics.utils import DEFAULT_CFG


@torch.inference_mode()
def full_moments(net,ds,part):
    """Use all patch positions. No class, label, short-axis mask or direction enters this calculation."""
    buffers={}
    counts={}
    def capture(k):
        def call(module,args):
            x=args[0]
            a=module.conv.in_channels
            p=patches(x,module.conv.stride[0]).permute(1,0,2,3).reshape(a,9,-1)
            buffers[k].add_(p@p.transpose(1,2))
            counts[k]+=p.shape[-1]
        return call
    hooks=[]
    for key,m in eligible(net).items():
        buffers[key]=torch.zeros((m.conv.in_channels,9,9),dtype=torch.float64,device="cuda:0")
        counts[key]=0
        hooks.append(m.register_forward_pre_hook(capture(key)))
    try:
        net.cuda()
        for x,_,_ in read_images(ds,part,4):
            net(x.cuda())
        net.cpu()
    finally:
        for h in hooks:
            h.remove()
    return {k:{"full":(v/counts[k]).cpu()} for k,v in buffers.items()}


def generic(p):
    with np.load(p,allow_pickle=False) as raw:
        return {k.rsplit("/",1)[0]:{"full":torch.from_numpy(raw[k])} for k in raw.files if k.endswith("/full")}


def compute(ds,s,ver):
    setup()
    parent,path=pretrained(ds,s,ver["parent"],torch.device("cpu"))
    initial=state_hash(parent)
    compact=ver["compression"]=="depthwise"
    source,test=sample_set(ds)
    root=RUNS/"section/pilot"/ds
    prev=read_json(root/"record.json")
    assert [z[0].name for z in source]==prev["fit"]
    assert [z[0].name for z in test]==prev["hold"]
    stats=None
    if compact:
        if s==42 and ver["parent"]=="fullspan":
            assert digest(root/"fit.npz")==prev["arrays"]["fit.npz"]
            assert digest(path)==prev["source_hash"]
            stats=generic(root/"fit.npz")
        else:
            stats=full_moments(parent,ds,source)
        net,dense=convert(parent,stats)
        if s==42 and ver["parent"]=="fullspan":
            assert state_hash(net)==prev["state"]["standard"]
    else:
        net=parent
        dense=parent
    assert state_hash(parent)==initial
    restored=new_model(parent.model[-1].nc,compact)
    restored.load_state_dict(net.state_dict(),strict=True)
    assert state_hash(net)==state_hash(restored)
    restored.args=deepcopy(DEFAULT_CFG)
    if ver["loss"]=="span":
        restored.criterion=make_criterion(restored,"span")
    restored.criterion=None
    restored.eval()
    p=verify_model(restored,parent.model[-1].nc,compact)
    n,g=profile_model(restored)
    assert p==n
    ops=g+(51200 if ver["loss"]=="span" else 0)
    if not compact:
        assert (n,ops)==BASE[ds]
    else:
        assert p==prev["graph"]["parameters"] and ops==prev["graph"]["ops"]-(0 if ver["loss"]=="span" else 51200)
        assert 4*n<=3*BASE[ds][0] and 4*ops<=3*BASE[ds][1]
    x=next(read_images(ds,test,2))[0]
    with torch.inference_mode():
        a=net(x)[0]
        b=restored(x)[0]
        c=dense(x)[0]
        assert torch.isfinite(b).all()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        gap=float((b-c).abs().max())
        assert gap<.08,gap
    assert state_hash(net)==state_hash(restored)
    params={k:v.detach().cpu().contiguous() for k,v in restored.state_dict().items()}
    return params,dict(parent=path.relative_to(ROOT).as_posix(),parent_sha256=digest(path),parent_state=initial,
              initial_state_sha256=state_hash(restored),parameters=p,ops=ops,compact=compact,mode=ver["compression"],
              fit=[z[0].name for z in source] if compact else [],dense_gap=gap,restoration_equal=True),stats


def load_initial(n):
    ds,v,s=identity(n)
    rule=arm(n)
    folder=bank(n)
    meta=read_json(folder/"summary.json")
    assert meta["name"]==n and meta["lock"]==digest(LOCK)
    assert meta["compact"]==(rule["compression"]=="depthwise") and meta["mode"]==rule["compression"]
    assert meta["parent"]=="runs/"+reference(ds,rule["parent"],s)+"/weights/last.pt"
    assert digest(ROOT/meta["parent"])==meta["parent_sha256"]
    if meta["compact"]:
        assert digest(folder/"moments.npz")==meta["moments"]
    if v=="solo":
        item=read_json(bank(f"px_{ds}_exchange_s{s}")/"summary.json")
        assert item["initial_state_sha256"]==meta["initial_state_sha256"]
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
    if v=="solo":
        paired=f"px_{ds}_exchange_s{s}"
        file,meta=load_initial(paired)
        params=torch.load(file,map_location="cpu",weights_only=True)
        stats=generic(bank(paired)/"moments.npz")
        meta["paired"]=paired
    else:
        params,meta,stats=compute(ds,s,rule)
        meta["paired"]=None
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
