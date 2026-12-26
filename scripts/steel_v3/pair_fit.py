"""Train the integrated interval projection. Final epoch only; no searched checkpoints."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from scripts.steel_v3 import pair_data as B,pair_probe
from scripts.steel_v3.pair_data import C,RUN,OUT,LOCK,ROOT,DOC,M
from pathlib import Path
import sys,time,numpy as np,torch
EPOCHS=32
BATCH=256
MODEL_TYPES=M.TYPES
PLANS=("margins",)

def init():
    C.guard()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
def deps(ds):
    seq=[C.FOLDS[ds],ROOT/f"configs/{ds}.yaml",C.ROOT/"reports/contour_nested/membership.json",
        C.ROOT/"reports/contour_nested/capture_lock.json"]
    for i in range(3):
        for kind in ("inner","student"):
            d=C.R/f"nested_{ds}_{kind}{i}"
            seq.extend(d/p for p in ("record.json","membership.json","weights/last.pt"))
            for j in range(3):
                if (i==j)!=(kind=="student"):continue
                v=C.R/f"contour_nested_candidates/{ds}/{kind}{i}_on{j}"
                seq.extend([v/"receipt.json",v/"original.npz"])
    return seq
def lock():
    q=C.load(OUT/"probe.json");C.check(q["files"]);assert min(q["budget"]["reduction"])>=25
    files=[Path(__file__),Path(B.__file__),Path(C.__file__),ROOT/"scripts/steel_v3/pair_screen.py",LOCK.parent/"probe.json",
        DOC,OUT/"立项与查新.md",OUT/"training_probe.json",ROOT/"scripts/steel_v3/mirror_diag.py",
        *[ROOT/x for x in q["files"]],ROOT/"scripts/contour_nested/score.py",ROOT/"scripts/contour_nested/layout.py",
        ROOT/"scripts/crossfit/capture.py",ROOT/"scripts/metrics.py",ROOT/"scripts/bootstrap.py",
        ROOT/"reports/protocol/R0五种子比较预设.md",ROOT/".venv/Lib/site-packages/ultralytics/utils/nms.py",
        ROOT/".venv/Lib/site-packages/ultralytics/nn/tasks.py",*deps("neu")]
    C.lock(LOCK,files,epochs=EPOCHS,batch=BATCH,seed=C.SEEDS,outer_seeds=[912,913,914],
        arms=M.ARMS,models=MODEL_TYPES,n_anchors=M.K,off="student",auxiliaries=[])
def check(ds,stage):
    assert ds in C.NAMES
    cfg=C.load(LOCK);C.check(cfg["files"])
    assert cfg["epochs"]==EPOCHS and cfg["batch"]==BATCH and cfg["arms"]==list(M.ARMS)
    if ds=="gc10":
        assert C.load(OUT/"neu/formal.json")["advance_gc10"]
        C.check(C.load(OUT/ds/"pre.json")["files"])
    if stage=="full":
        info=C.load(OUT/ds/"screen.json")
        assert info["advance"] and info["lock"]==C.sha(LOCK);C.check(info["files"])
    else:assert stage=="outer"
def folder(ds,k,s):
    assert (k is None and s in C.SEEDS) or (k in range(3) and s==912+k)
    return RUN/ds/("full" if k is None else f"hold{k}")/f"s{s}"
def receipt(ds,k,s,kind):
    return folder(ds,k,s)/(kind+".json")
def restore(ds,k,s,kind,device="cuda"):
    path=folder(ds,k,s)/(kind+".npz")
    r=C.load(receipt(ds,k,s,kind))
    assert r["sha"]==C.sha(path) and r["lock"]==C.sha(LOCK)
    assert r["kind"]==kind and r["epochs"]==EPOCHS and r["seed"]==s and r["exclude"]==k
    m=M.Interval(C.WINDOW[ds],C.SHAPE[ds],kind)
    with np.load(path,allow_pickle=False) as z:
        m.load_state_dict({p:torch.as_tensor(z[p]) for p in z.files},strict=True)
    return m.eval().requires_grad_(False).to(device)
def train(data,ds,k,s,kind,summary):
    path=folder(ds,k,s)/(kind+".npz");meta=receipt(ds,k,s,kind)
    if meta.exists():
        assert C.load(meta)["sampling"]==summary
        restore(ds,k,s,kind,"cpu");return
    assert not path.exists()
    torch.manual_seed(s)
    m=M.Interval(C.WINDOW[ds],C.SHAPE[ds],kind).cuda().train()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
    src=torch.Generator(device="cuda").manual_seed(s)
    a,rms,sides,meta_x,target,weight,real=data
    weight=weight/weight.mean()
    trace=[];start=C.stamp();init_time=time.perf_counter()
    for e in range(EPOCHS):
        order=torch.randperm(len(a),generator=src,device="cuda")
        lr=.00012+.5*(.002-.00012)*(1+np.cos(np.pi*e/(EPOCHS-1)))
        opt.param_groups[0]["lr"]=float(lr)
        loss0=[]
        for idx in order.split(BATCH):
            # Both tied and untied controls see identical random reversals of the measurement axis.
            reverse=torch.rand((len(idx),2,1),generator=src,device="cuda")<.5
            g=a.index_select(0,idx);r=rms.index_select(0,idx);t=sides.index_select(0,idx)
            y=target.index_select(0,idx)
            g=torch.where(reverse,g.index_select(-1,m.section.reversed),g)
            t=torch.where(reverse,t.unflatten(-1,(3,2)).flip(-1).flatten(-2),t)
            y=torch.cat((torch.where(reverse,-y[...,:1],y[...,:1]),y[...,1:]),-1)
            logits=m.logits((g,r,t,meta_x.index_select(0,idx)))
            loss=m.objective(logits,y,weight.index_select(0,idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
            opt.step()
            loss0.append(loss.detach())
        avg=float(torch.stack(loss0).mean())
        assert np.isfinite(avg)
        trace.append([e+1,lr,len(order),len(loss0),avg])
    assert all(v.isfinite().all() for v in m.state_dict().values())
    torch.cuda.synchronize()
    secs=time.perf_counter()-init_time
    C.save_np(path,**{q:x.detach().cpu().numpy() for q,x in m.state_dict().items()})
    C.save(meta,dict(lock=C.sha(LOCK),dataset=ds,kind=kind,started=start,ended=C.stamp(),seconds=secs,
          seed=s,exclude=k,sampling=summary,sha=C.sha(path),history=trace,epochs=EPOCHS,
          only_training=True,detector_frozen=True,torch=torch.__version__,cuda=torch.version.cuda))
    z=restore(ds,k,s,kind)
    with torch.no_grad():
        f=[x[:32] for x in data[:4]]
        torch.testing.assert_close(z.logits(f),m.logits(f),rtol=0,atol=0)
    print(C.stamp(),ds,k,s,kind,round(secs,2),round(trace[-1][-1],5),C.sha(path),flush=True)

def run(ds,stage):
    check(ds,stage)
    for k in ([None] if stage=="full" else range(3)):
        seeds=C.SEEDS if k is None else (912+k,)
        data,summary=B.cache(ds,k)
        for s in seeds:
            for kind in MODEL_TYPES:train(data,ds,k,s,kind,summary)
        del data;torch.cuda.empty_cache()
if __name__=="__main__":
    init();a=sys.argv[1]
    if a=="lock":lock()
    elif a in ("outer","full"):run(sys.argv[2],a)
    else:raise ValueError(a)
