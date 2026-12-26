"""Test real train inputs, backpropagation, SVD replay, zero foreground and isolated deployment."""
import argparse
from copy import deepcopy
import torch,numpy as np,yaml
from scripts.transverse.gate import ROOT,DATA,read_json,digest,bank
REPORT=ROOT/"reports/exposure"
PLAN=ROOT/"configs/exposure/experiment.yaml"
from scripts.transverse.prepare import compute,verify_model,new_model,state_hash,DEFAULT_CFG,make_criterion,write_json
from scripts.transverse.initialize import pretrained
from scripts.transverse.verify_events import examine
from scripts.exposure.verify_events import reconstruct
from scripts.interval.check import batch
from models.transverse.projection import sanity
from models.transverse.loss import Transfer
from models.exposure.average import Integrator

def unit(device):
    """Two epochs including a carry, different masses, a frozen tensor, and empty update."""
    sanity(device)
    import torch.nn as nn
    from ultralytics.utils.torch_utils import ModelEMA
    mod=nn.Sequential(nn.Linear(5,8),nn.BatchNorm1d(8),nn.Linear(8,4)).to(device)
    saved=ModelEMA(mod)
    vanilla=ModelEMA(mod)
    mod[0].weight.requires_grad_(False)
    monitor=nn.Identity()
    c=Integrator()
    prior=None
    w=[]
    for ep in range(2):
        c.start(mod,saved.ema,monitor)
        for i in range(13):
            c.before()
            n=5
            b=torch.tensor([[[0,0,1,6],[0,0,5,3],[0,0,4,1],[0,0,2,1],[0,0,5,1]]],dtype=torch.float32,device=device)
            q=torch.rand(1,n,3,device=device)
            sel=torch.rand((1,n),device=device)>.2
            if i in (1,2,3):sel.zero_()
            c.record(None,(0,0,0,b,q,0,sel,0,0))
            if c.seen%3:continue
            with torch.no_grad():
                for x in mod.parameters():x.add_(torch.randn_like(x)*.01)
                mod[1].running_mean.add_(.05)
            vanilla.update(mod)
            saved.update(mod)
            c.step(mod)
        r=c.end(saved.ema)
        r["n_batches"]=13
        w.append(reconstruct(r,prior))
        prior=r["remainder"]
        assert all(torch.equal(v,c.original[k]) for k,v in vanilla.ema.state_dict().items())
    print(device,'trajectory, zero-step, original EMA, state probes and carry checked',max(w))

def check_net(ds,ver,device):
    nc=dict(neu=6,gc10=10)[ds]
    net=new_model(nc,True)
    folder=bank(f"tv_{ds}_ordinary_s42")
    meta=read_json(folder/"summary.json")
    assert meta["file_sha256"]==digest(folder/"initial.pt")
    weights=torch.load(folder/"initial.pt",weights_only=True,map_location="cpu")
    net.load_state_dict(weights,strict=True)
    assert state_hash(net)==meta["initial_state_sha256"]
    assert verify_model(net,nc,True)==meta["parameters"]
    net.args=deepcopy(DEFAULT_CFG)
    net.to(device)
    teacher,_=pretrained(ds,42,ver["parent"],torch.device(device))
    assert state_hash(teacher)==meta["parent_state"]
    native=make_criterion(net,"span") if ver["loss"]=="span" else net.init_criterion()
    net.train()
    data=batch(ds,device)
    empty={k:v if k=="img" else v[:0] for k,v in data.items()}
    out={}
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    for title,mode,amp,info in (("float",ver["objective"],False,data),
            ("amp",ver["objective"],True,data),("empty",ver["objective"],True,empty)):
        net.zero_grad(set_to_none=True)
        net.criterion=native
        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
            pred=net(info["img"])
            plain=net.loss(info,pred)[0]
            guide=Transfer(native,teacher,"full")
            net.criterion=guide
            agg=Integrator()
            shadow=deepcopy(net.model)
            agg.start(net.model,shadow,guide.bbox_loss)
            agg.before()
            loss=net.loss(info,pred)[0]
        assert loss.shape==(3,) and loss.isfinite().all()
        assert torch.equal(loss[1:],plain[1:])
        if title=="empty":
            assert torch.equal(loss,plain)
        else:
            assert not torch.equal(loss[0],plain[0])
        feats=pred["feats"]
        relative=0.
        if title in ("float","amp"):
            g=torch.autograd.grad(plain.sum(),feats,retain_graph=True)
            d=torch.autograd.grad(loss.sum()-plain.sum(),feats,retain_graph=True)
            relative=float((sum(k.float().square().sum() for k in d)/sum(k.float().square().sum() for k in g)).sqrt())
            assert np.isfinite(relative) and relative>0
            term=guide.observations[0][1][-1]
            assert torch.isfinite(term) and term.item()>0
        loss.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        assert all(p.grad is None for p in teacher.parameters())
        agg.step(net.model)
        snapshot=agg.end(shadow)
        snapshot["n_batches"]=1
        residual=reconstruct(snapshot)
        if title=="empty":
            assert snapshot["updates"][0,3]==0
            assert not guide.example and not len(guide.observations[0][0])
            continue
        trace=guide.drain()
        assert np.array_equal(snapshot["positions"][:,:3],trace["rows"][:,:3])
        np.testing.assert_allclose(trace["rows"][:,5:7],snapshot["positions"][:,3:5]*trace["rows"][:,3:4],rtol=0,atol=1e-4)
        obs=examine(trace,"full")
        assert snapshot["updates"][0,3]>0 and obs["thin"]>0 and (obs["added"]>0)==(mode!="none")
        out[title]=dict(loss=loss.detach().tolist(),base=plain.detach().tolist(),events=obs,gradient_ratio=relative)
    assert state_hash(teacher)==meta["parent_state"]
    net.criterion=native
    return dict(parameters=meta["parameters"],ops=meta["ops"]+51200,initial=meta["initial_state_sha256"],cases=out,
            peak_MB=torch.cuda.max_memory_allocated()/1e6 if device=="cuda" else None)


def main(action):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    study=yaml.safe_load(PLAN.read_text("utf-8"))
    unit("cpu")
    if action=="unit":
        return
    values={}
    device="cpu" if action=="cpu" else "cuda"
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if device=="cuda":unit(device)
    for ds in DATA:
        for v,ver in study["versions"].items():
            res=check_net(ds,ver,device)
            values[ds+"_"+v]=res
            print(ds,v,res["cases"]["amp"]["gradient_ratio"],res["peak_MB"],flush=True)
    src=["scripts/exposure/check.py","models/exposure/average.py","scripts/exposure/verify_events.py","configs/exposure/experiment.yaml"]
    files={p:digest(ROOT/p) for p in src}
    path=REPORT/"preflight.json"
    if action=="write":
        assert not path.exists() and not (REPORT/"study_lock.json").exists()
        write_json(path,dict(code=files,values=values))
    if action=="verify":
        assert files==read_json(path)["code"]
        assert all(x["initial"]==read_json(path)["values"][k]["initial"] for k,x in values.items())
    print("Integration, forward, backward, empty assignment, native matching, FP32/BF16, both datasets checked",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("unit","cpu","preview","write","verify"))
    main(p.parse_args().action)
