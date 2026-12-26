"""Pre-training equivalence, signed derivative, full-batch DFL, and CPU/GPU integration checks."""
import argparse
from copy import deepcopy
import torch,numpy as np,yaml
from scripts.interval.gate import FILES,ROOT,DATA,REPORT,PLAN,read_json,digest
from scripts.interval.prepare import compute,verify_model,new_model,state_hash,DEFAULT_CFG,make_criterion,write_json
from scripts.interval.verify_events import examine
from scripts.peer.prepare import sample_set,read_images
from scripts.interval.diagnose import test
from models.interval.loss import ConditionalOverlap
from models.interval.geometry import joint,score
from ultralytics.utils.metrics import bbox_iou


def batch(ds,device):
    part,_=sample_set(ds)
    candidates=[]
    for x,gt,thin in read_images(ds,part,8):
        for k in range(len(x)):
            if thin[k].any():
                candidates.append((x[k].clone(),gt[k][gt[k,:,3]>0].clone()))
            if len(candidates)==8:
                break
        if len(candidates)==8:
            break
    assert len(candidates)==8
    img=torch.stack([x for x,_ in candidates]).to(device)
    rows=torch.cat([g for _,g in candidates],0)
    idx=torch.cat([torch.full((len(g),),float(i)) for i,(_,g) in enumerate(candidates)])
    return dict(img=img,bboxes=(rows[:,1:]/640).to(device),cls=rows[:,:1].to(device),batch_idx=idx.to(device))


def example(device):
    d=torch.tensor([.2,-.13,.04,0.,.07],device=device,dtype=torch.float64,requires_grad=True)
    scale=torch.tensor([1.2,.9,1.3,1.1,1.5],device=device,dtype=torch.float64,requires_grad=True)
    L=torch.tensor([5.,8.,4.,7.,2.],device=device,dtype=torch.float64)
    gt=torch.stack([-.5*torch.ones_like(d),-L/2,.5*torch.ones_like(d),L/2],1)
    p=torch.stack([d-.5*scale,-L/2,d+.5*scale,L/2],1)
    score1=score(p,gt,"short")
    ref=bbox_iou(p,gt,xywh=False,CIoU=True)
    assert torch.equal(score1[-1],ref[-1])
    gradients=torch.autograd.grad(ref.sum(),(d,scale),retain_graph=True)
    dc,dw=torch.autograd.grad(score1.sum(),(d,scale),retain_graph=True)
    assert dw[0]<0<gradients[1][0] and abs(float(dc[2]))>abs(float(gradients[0][2]))
    assert torch.all(dw[:4]*(scale[:4]-1)<0) and torch.all(dc[:3]*d[:3]<0)
    assert dw[-1]==gradients[1][-1] and dc[-1]==gradients[0][-1]
    assert torch.allclose(joint(p,gt)[0],torch.tensor([.8/1.2/1.2],device=device,dtype=torch.float64))
    return dict(before=float(gradients[1][0]),after=float(dw[0]))


def check_net(ds,ver,device):
    net=new_model(dict(neu=6,gc10=10)[ds],True)
    weights,meta,stats=compute(ds,42,ver)
    assert len(stats)==27
    net.load_state_dict(weights,strict=True)
    assert state_hash(net)==meta["initial_state_sha256"]
    assert verify_model(net,net.model[-1].nc,True)==meta["parameters"]
    net.args=deepcopy(DEFAULT_CFG)
    net.to(device)
    net.criterion=make_criterion(net,"span") if ver["loss"]=="span" else net.init_criterion()
    native=net.criterion.bbox_loss
    net.train()
    data=batch(ds,device)
    empty={k:v if k=="img" else v[:0] for k,v in data.items()}
    out={}
    for title,mode,amp,info in (("native","none",False,data),("float",ver["objective"],False,data),
              ("amp",ver["objective"],True,data),("empty",ver["objective"],True,empty)):
        net.zero_grad(set_to_none=True)
        net.criterion.bbox_loss=native
        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
            pred=net(info["img"])
            plain=net.loss(info,pred)[0]
            wrapped=ConditionalOverlap(native,mode)
            net.criterion.bbox_loss=wrapped
            loss=net.loss(info,pred)[0]
        assert loss.shape==(3,) and loss.isfinite().all()
        assert torch.equal(loss[1:],plain[1:])
        if title in ("empty","native"):
            assert torch.equal(loss,plain)
        else:
            assert not torch.equal(loss[0],plain[0])
        loss.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        if title=="empty":
            assert wrapped.sample is None and all(len(row)==0 for row,_ in wrapped.observations)
            continue
        trace=wrapped.drain()
        obs=examine(trace,mode,ver["loss"])
        assert obs["checked_dfl"]>0 and (obs["active"]>0)==(mode!="none")
        out[title]=dict(loss=loss.detach().tolist(),base=plain.detach().tolist(),events=obs)
    net.criterion.bbox_loss=native
    return dict(parameters=meta["parameters"],ops=meta["ops"],initial=meta["initial_state_sha256"],cases=out)


def main(action):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    assert len(FILES)==len(set(FILES))
    study=yaml.safe_load(PLAN.read_text("utf-8"))
    print("Geometric identities",test(),"gradient direction",example("cpu"),flush=True)
    if action=="unit":
        return
    values={}
    gpu=action!="cpu"
    device="cuda" if gpu else "cpu"
    if gpu:
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        assert torch.cuda.is_bf16_supported()
        example("cuda")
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
    print(device,"independent coordinates, FP32 & BF16, original DFL, empty labels, gradients passed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("unit","cpu","write","verify"))
    main(p.parse_args().action)
