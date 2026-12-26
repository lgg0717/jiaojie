"""Test real train inputs, backpropagation, difference channels, zero foreground and isolated deployment."""
import argparse
from copy import deepcopy
import torch,numpy as np,yaml
from scripts.transverse.gate import ROOT,DATA,read_json,digest
REPORT=ROOT/"reports/cosection"
PLAN=ROOT/"configs/cosection/experiment.yaml"
from scripts.transverse.prepare import state_hash,DEFAULT_CFG,make_criterion,write_json
from scripts.transverse.initialize import pretrained
from scripts.rim.verify_events import ordinary
from scripts.subspace.sample import read_images
from models.transverse.projection import sanity
from models.transverse.loss import Transfer
from scripts.cosection.prepare import restored,verify_model
from models.cosection.detail import Local,LEVELS,KINDS,EXTRA_COST
from scripts.subspace.diagnose import profile_model,BASE
from scripts.cosection.sanity import verify


def unit(device):
    sanity(device)
    from models.repay.mean import unit as shadow_test
    shadow_test(device)

def sample(ds):
    names=[]
    for f in sorted((ROOT/'data'/ds/'images/train').glob('*.jpg')):
        p=f.parents[2]/'labels/train'/(f.stem+'.txt')
        a=np.fromstring(p.read_text('utf-8-sig'),sep=' ').reshape(-1,5)
        wh=a[:,3:]*dict(neu=(200,200),gc10=(2048,1000))[ds]
        if np.any(wh.max(1)>=4*wh.min(1)):names.append(f)
        if len(names)==16:break
    x,t,g=next(read_images(ds,[(p,0,0)for p in names],batch=16))
    valid=(t[:,:,3:]>0).all(2)
    indices=valid.nonzero()[:,0].float()
    y=t[valid]
    return dict(img=(x*255.).round().to(torch.uint8),im_file=tuple(map(str,names)),cls=y[:,:1],
                bboxes=y[:,1:]/640.,batch_idx=indices)

def check_net(ds,ver,device):
    nc=dict(neu=6,gc10=10)[ds]
    mode=ver["objective"]
    net,_,meta=restored(f"cs_{ds}_{mode}_s42",nc,prerequisite=False)
    assert verify_model(net,nc,True)==meta["parameters"]
    assert net.yaml["steel_architecture"]==("section" if mode=="off" else "cosection")
    net.args=deepcopy(DEFAULT_CFG)
    net.to(device)
    teacher,_=pretrained(ds,42,ver["parent"],torch.device(device))
    assert state_hash(teacher)==meta["parent_state"]
    assert ver["parent"]=="r0" and meta["parent"]==f"runs/{ds}_r0_s42/weights/best.pt"
    native=make_criterion(net,"span") if ver["loss"]=="span" else net.init_criterion()
    net.train()
    out={}
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    mode=ver["objective"]
    plans=[('empty',True),('float',False),('amp',True)]
    for title,amp in plans:
        batch=sample(ds)
        trace={}
        info={k:v.to(device)for k,v in batch.items()if torch.is_tensor(v)}
        info["img"]=info["img"].float()/255.
        if title=="empty":
            for k in ("batch_idx","cls","bboxes"):info[k]=info[k][:0]
        net.zero_grad(set_to_none=True)
        net.criterion=native
        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
            pred=net(info["img"])
            plain=net.loss(info,pred)[0]
            guide=Transfer(native,teacher,"full")
            net.criterion=guide
            loss=net.loss(info,pred)[0]
        assert loss.shape==(3,) and loss.isfinite().all()
        assert len(info["img"])==len(batch["img"])
        assert torch.equal(loss[1],plain[1])
        assert torch.equal(loss[2],plain[2])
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
        if title=="empty":
            assert not guide.example and not len(guide.observations[0][0])
            continue
        trace.update(guide.drain())
        obs=ordinary(trace,"full")
        assert obs["thin"]>0 and obs["added"]>0
        grad=[float(net.model[j][1].conv.weight.grad[:,4*c:].norm())for j,c in zip(LEVELS,(64,128))]if mode!="off" else []
        assert len(grad)==(2 if mode!='off' else 0) and all(d>0 and np.isfinite(d) for d in grad)
        obs['gradient_norm']=grad
        out[title]=dict(loss=loss.detach().tolist(),base=plain.detach().tolist(),events=obs,gradient_ratio=relative)
    assert state_hash(teacher)==meta["parent_state"]
    net.criterion=native
    return dict(parameters=meta["parameters"],ops=meta["ops"],initial=meta["initial_state_sha256"],cases=out,
            peak_MB=torch.cuda.max_memory_allocated()/1e6 if device=="cuda" else None)


@torch.inference_mode()
def agreement():
    from scripts.cosection.prepare import new_model
    from scripts.cosection.gate import PASSES
    inputs=sample("neu")["img"][:2].float()/255
    states={}
    for n in (*PASSES,"cs_neu_off_s42"):
        net,src,meta=restored(n,6,prerequisite=False)
        raw=new_model(6,True)
        raw.load_state_dict(torch.load(src,map_location="cpu",weights_only=True),strict=True)
        assert state_hash(raw)==meta["base_hash"]
        a=raw.eval()(inputs)[0];b=net.eval()(inputs)[0]
        delta=float(abs(a-b).max())
        assert delta<.02,delta
        if meta["design"]!="off":
            for j,c in zip(LEVELS,(64,128)):
                assert torch.equal(net.model[j][1].conv.weight[:,:4*c],raw.model[j][1].conv.weight)
        p,ops=profile_model(net)
        ops+=51200+int(meta["design"]!="off")*EXTRA_COST
        assert p==meta["parameters"] and ops==meta["ops"],(p,ops,meta["ops"])
        assert 4*p<=3*BASE["neu"][0] and 4*ops<=3*BASE["neu"][1]
        states[n]=dict(initial=meta["initial_state_sha256"],parameters=p,ops=ops,base=meta["base_hash"],initial_abs=delta)
    for s in (42,43,44):assert len({states[f"cs_neu_{v}_s{s}"]["initial"] for v in KINDS})==1
    return states

def main(action):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    policy=yaml.safe_load(PLAN.read_text("utf-8"))
    unit("cpu")
    view=verify()
    if action=="unit":return
    device="cpu" if action=="cpu" else "cuda"
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if device=="cuda":unit(device)
    states=agreement()
    print("identities",len(states),max(d["initial_abs"] for d in states.values()),flush=True)
    values={}
    for v,ver in policy["versions"].items():
        res=check_net("neu",ver,device)
        values[v]=res
        print(v,res["cases"]["amp"]["gradient_ratio"],res["peak_MB"],flush=True)
    src=["scripts/cosection/"+v+".py"for v in ("check","prepare","sanity","trial","audit","series")]+[
        "scripts/rim/verify_events.py","models/repay/mean.py","models/cosection/detail.py","configs/cosection/experiment.yaml"]
    files={p:digest(ROOT/p) for p in src}
    path=REPORT/"preflight.json"
    if action=="write":
        assert not path.exists() and not (REPORT/"study_lock.json").exists()
        write_json(path,dict(code=files,values=values,native=view,states=states))
    if action=="verify":
        frozen=read_json(path)
        assert files==frozen["code"] and frozen["native"]==view
        assert all(values[k]["initial"]==frozen["values"][k]["initial"] for k in values)
        for n,row in states.items():
            for k,h in row.items():
                if k!="initial_abs":assert h==frozen["states"][n][k]
    print("NEU boot, budget, gradient, empty assignment, native matching, FP32/BF16 verified",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("unit","cpu","preview","write","verify"))
    main(p.parse_args().action)
