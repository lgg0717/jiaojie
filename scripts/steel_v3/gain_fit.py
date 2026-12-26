"""Train D3 on real out-of-fold student or nested inner proposals. No development observations."""
from scripts.steel_v3 import gain_data as D,gain_probe as P,pair_fit as Archive
from scripts.steel_v3.gain_data import B,C,M,LOCK,ROOT,OUT,RUN
from pathlib import Path
import sys,torch,numpy as np,time
EPOCHS=24
BATCH=768
STUDY="gain"
init=P.init
deps=Archive.deps
def lock():
    q=C.load(OUT/"probe.json");C.check(q["files"])
    assert P.flags()==q["flags"] and min(q["budget"]["reduction"])>=25
    C.check(C.load(OUT/"training_diagnosis.json")["files"])
    files=[Path(__file__),Path(Archive.__file__),ROOT/"scripts/steel_v3/gain_screen.py",
        ROOT/"scripts/steel_v3/gain_formal.py",ROOT/"scripts/steel_v3/reporting.py",
        OUT/"依据与查新.md",OUT/"预设.md",OUT/"training_diagnosis.json",
        OUT/"probe.json",OUT/"smoke.json",ROOT/"scripts/steel_v3/gain_smoke.py",
        *[ROOT/x for x in q["files"]],ROOT/"scripts/contour_nested/score.py",ROOT/"scripts/contour_nested/layout.py",
        ROOT/"scripts/crossfit/capture.py",ROOT/"scripts/metrics.py",ROOT/"scripts/bootstrap.py",
        ROOT/"reports/protocol/R0五种子比较预设.md",ROOT/".venv/Lib/site-packages/ultralytics/utils/nms.py",
        ROOT/".venv/Lib/site-packages/ultralytics/nn/tasks.py",*deps("neu")]
    C.check(C.load(OUT/"smoke.json")["files"])
    C.lock(LOCK,files,epochs=EPOCHS,batch=BATCH,seeds=C.SEEDS,outer=[912,913,914],
        arms=M.ARMS,models=M.TYPES,n_anchors=M.K,off="student",auxiliaries=[],flags=P.flags())
def check(ds,stage):
    assert ds in C.NAMES
    cfg=C.load(LOCK);C.check(cfg["files"])
    assert cfg["epochs"]==EPOCHS and cfg["batch"]==BATCH and cfg["arms"]==list(M.ARMS)
    assert P.flags()==cfg["flags"]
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
    m=M.Gain(C.WINDOW[ds],C.SHAPE[ds],kind)
    with np.load(path,allow_pickle=False) as z:
        m.load_state_dict({p:torch.as_tensor(z[p]) for p in z.files},strict=True)
    return m.eval().requires_grad_(False).to(device)

def optimize(m,batch,opt,kind):
    out=m.fc(batch[0])
    loss=D.loss(kind,out,*batch[1:])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
    opt.step()
    return loss.detach()

def train(data,ds,k,s,kind,summary):
    path=folder(ds,k,s)/(kind+".npz");meta=receipt(ds,k,s,kind)
    if meta.exists():
        assert C.load(meta)["sampling"]==summary
        restore(ds,k,s,kind,"cpu");return
    assert not path.exists()
    torch.manual_seed(s)
    m=M.Gain(C.WINDOW[ds],C.SHAPE[ds],kind).cuda().train()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
    src=torch.Generator(device="cuda").manual_seed(s)
    block=D.batches(data,kind)
    trace=[];start=C.stamp();torch.cuda.synchronize();tic=time.perf_counter()
    for e in range(EPOCHS):
        order=torch.randperm(len(block[0]),generator=src,device="cuda")
        lr=.00012+.5*(.002-.00012)*(1+np.cos(np.pi*e/(EPOCHS-1)))
        opt.param_groups[0]["lr"]=float(lr)
        losses=[]
        for idx in order.split(BATCH):
            batch=[q.index_select(0,idx) for q in block]
            losses.append(optimize(m,batch,opt,kind))
        avg=float(torch.stack(losses).mean())
        assert np.isfinite(avg)
        trace.append([e+1,lr,len(order),len(losses),avg])
    assert all(q.isfinite().all() for q in m.state_dict().values())
    torch.cuda.synchronize();secs=time.perf_counter()-tic
    C.save_np(path,**{q:x.detach().cpu().numpy() for q,x in m.state_dict().items()})
    C.save(meta,dict(lock=C.sha(LOCK),dataset=ds,kind=kind,started=start,ended=C.stamp(),seconds=secs,
          seed=s,exclude=k,sampling=summary,sha=C.sha(path),history=trace,epochs=EPOCHS,
          only_training=True,detector_frozen=True,torch=torch.__version__,cuda=torch.version.cuda))
    z=restore(ds,k,s,kind)
    with torch.no_grad():
        f=block[0][:32]
        torch.testing.assert_close(z.fc(f),m.fc(f),rtol=0,atol=0)
    print(C.stamp(),ds,k,s,kind,round(secs,2),round(trace[-1][-1],5),C.sha(path),flush=True)
def run(ds,stage):
    check(ds,stage)
    for k in ([None] if stage=="full" else range(3)):
        seeds=C.SEEDS if k is None else (912+k,)
        data,summary=D.cache(ds,k)
        for s in seeds:
            for kind in M.TYPES:train(data,ds,k,s,kind,summary)
        del data;torch.cuda.empty_cache()
if __name__=="__main__":
    init();a=sys.argv[1]
    if a=="lock":lock()
    elif a in ("outer","full"):run(sys.argv[2],a)
    else:raise ValueError(a)
