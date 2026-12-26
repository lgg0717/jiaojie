"""Test real train inputs, backpropagation, SVD replay, zero foreground and isolated deployment."""
import argparse
from copy import deepcopy
import torch,numpy as np,yaml
from scripts.transverse.gate import FILES,ROOT,DATA,REPORT,PLAN,read_json,digest
from scripts.transverse.prepare import compute,verify_model,new_model,state_hash,DEFAULT_CFG,make_criterion,write_json
from scripts.transverse.initialize import pretrained
from scripts.transverse.verify_events import examine
from scripts.interval.check import batch
from models.transverse.projection import sanity
from models.transverse.loss import Transfer,reduce_loss


def unit(device):
    sanity(device)
    tiny=torch.tensor([[1.,.6,.3,.1],[1.,.4,.1,.3]],device=device)
    w=torch.tensor([4.,6.],device=device)
    h=torch.tensor([16.,7.],device=device)
    for mode,goal in (("short",.8),("along",.6),("none",0),("full",.5)):
        add,general,_,_,_=reduce_loss(tiny,w,h,mode)
        assert abs(add.item()-goal)<1e-6
    assert not reduce_loss(tiny[:0],w[:0],h[:0],"short")[0].item()
    print(device,"objectives, empty support and strict aspect condition checked")


def check_net(ds,ver,device):
    nc=dict(neu=6,gc10=10)[ds]
    net=new_model(nc,True)
    weights,meta,stats=compute(ds,42,ver)
    assert len(stats)==27
    net.load_state_dict(weights,strict=True)
    assert state_hash(net)==meta["initial_state_sha256"]
    assert verify_model(net,nc,True)==meta["parameters"]
    net.args=deepcopy(DEFAULT_CFG)
    net.to(device)
    teacher,_=pretrained(ds,42,ver["parent"],torch.device(device))
    assert state_hash(teacher)==meta["parent_state"]
    if ver["parent"]=="fullspan":
        key=read_json(ROOT/f"runs/transverse/pilot/{ds}/init.json")
        assert meta["initial_state_sha256"]==key["initial_state_sha256"]
    native=make_criterion(net,"span") if ver["loss"]=="span" else net.init_criterion()
    net.train()
    data=batch(ds,device)
    empty={k:v if k=="img" else v[:0] for k,v in data.items()}
    out={}
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    for title,mode,amp,info in (("native","none",False,data),("float",ver["objective"],False,data),
            ("amp",ver["objective"],True,data),("empty",ver["objective"],True,empty)):
        net.zero_grad(set_to_none=True)
        net.criterion=native
        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
            pred=net(info["img"])
            plain=net.loss(info,pred)[0]
            guide=Transfer(native,teacher,mode)
            net.criterion=guide
            loss=net.loss(info,pred)[0]
        assert loss.shape==(3,) and loss.isfinite().all()
        assert torch.equal(loss[1:],plain[1:])
        if title in ("empty","native"):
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
        loss.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        assert all(p.grad is None for p in teacher.parameters())
        if title=="empty":
            assert not guide.example and not len(guide.observations[0][0])
            continue
        trace=guide.drain()
        obs=examine(trace,mode)
        assert obs["thin"]>0 and (obs["added"]>0)==(mode!="none")
        out[title]=dict(loss=loss.detach().tolist(),base=plain.detach().tolist(),events=obs,gradient_ratio=relative)
    assert state_hash(teacher)==meta["parent_state"]
    net.criterion=native
    return dict(parameters=meta["parameters"],ops=meta["ops"],initial=meta["initial_state_sha256"],cases=out,
            peak_MB=torch.cuda.max_memory_allocated()/1e6 if device=="cuda" else None)


def main(action):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    assert len(FILES)==len(set(FILES))
    study=yaml.safe_load(PLAN.read_text("utf-8"))
    unit("cpu")
    if action=="unit":
        return
    values={}
    gpu=action!="cpu"
    device="cuda" if gpu else "cpu"
    if gpu:
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        assert torch.cuda.is_bf16_supported()
        unit("cuda")
    for ds in DATA:
        for v in (("joint","ordinary","along") if gpu else ("joint",)):
            info=check_net(ds,study["versions"][v],device)
            values[f"{ds}_{v}"]=info
            print(ds,v,info["parameters"],info["ops"],info["cases"]["amp"]["events"]["max_error"],flush=True)
    if gpu:
        files={k:digest(ROOT/k) for k in FILES if k.startswith(("scripts/","models/","configs/"))}
        path=REPORT/"preflight.json"
        if action=="verify":
            a=read_json(path)
            assert files==a["code"]
            for k,x in values.items():
                assert all(a["values"][k][col]==x[col] for col in ("parameters","ops","initial"))
        else:
            assert not (REPORT/"study_lock.json").exists()
            write_json(path,dict(code=files,values=values))
    print(device,"projection SVD, FP32 & BF16, unmodified classification / DFL, no teacher gradients verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("unit","cpu","write","verify"))
    main(p.parse_args().action)
