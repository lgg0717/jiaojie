"""Read only formal validation inputs after the separate training-only gate is satisfied."""
from scripts.steel_v3 import phase_fit as F,phase_screen as H,reporting as R,ops
from scripts.steel_v2 import common as C
from scripts.steel_v3.reporting import A,S,ST
from pathlib import Path
from ultralytics.nn.tasks import load_checkpoint
import sys,numpy as np,torch
ARMS=F.D.ARMS

def lockfile(ds):return F.OUT/ds/"development_lock.json"

def cost(ds,k=None):
    layer=F.decoder(ds,k,"full")
    return ops.estimate(layer,len(C.NAMES[ds]),C.BASE[ds],C.COMPACT[ds])

def lock(ds):
    F.gate(ds)
    screen=F.OUT/ds/"screen.json"
    t=C.load(screen)
    assert t["advance"] and t["lock"]==C.sha(F.NEU)
    C.check(t["files"])
    p,m=F.paths(ds,None)
    C.check(C.load(m)["train"]["files"])
    assert C.sha(p)==C.load(m)["coefficients"]
    b=cost(ds)
    assert min(b["reduction"])>=25
    C.lock(lockfile(ds),[Path(__file__),Path(ops.__file__),F.NEU,screen,p,m,*R.deps(ds)],
        ds=ds,budget=b,arms=ARMS,ref=R.BASE,seed=C.SEEDS,replicates=5000,off="student",
        training_choice="no additional auxiliary",roles=R.ROLES,batch=8)

@torch.inference_mode()
def capture(ds,s,role):
    ref=S.check_reference(ds,s,role)
    checks=S.as_rows(ref)
    net,_=load_checkpoint(A.P.checkpoint(ds,s,"flat",role)/f"weights/{role}.pt",device="cuda:0",fuse=True)
    net.float().eval()
    assert net.model[-1].dfl.mode=="span"
    dec={q:F.decoder(ds,None,q,"cuda") for q in ARMS}
    result={q:[] for q in ARMS}
    for j in range(0,len(checks),8):
        x=A.V.tensor([A.get(ds,f["name"]) for f in ref["frames"][j:j+8]],ds,"cuda:0")
        y,raw=net(x)
        A.exact(H.nms(y),checks[j:j+8])
        step=net.model[-1].strides.view(1,-1,1)
        for q,layer in dec.items():
            z=layer(y,raw,step)
            assert z.isfinite().all() and (z[:,2:4]>0).all()
            result[q].extend(H.nms(z))
    for q in ARMS:
        dest=R.target(F.RUN,ds,role,s,q)
        R.save(dest,lockfile(ds),ref,result[q],f"phase_{ds}_{s}_{role}_{q}")
    print(C.stamp(),role,s,len(checks),"baseline exactly reproduced",flush=True)

def study(ds,replay):
    F.gate(ds)
    lock=lockfile(ds);meta=C.load(lock)
    C.check(meta["files"])
    assert meta["budget"]==cost(ds)
    for role in R.ROLES:
        if not replay:
            for s in C.SEEDS:capture(ds,s,role)
        cm=R.summary(F.OUT,F.RUN,lock,ds,role,ARMS)
        if role=="best":
            d=R.decision(ds,cm,meta["budget"])
            d.update(reference_extra={q:cm[q]["slender"] for q in ("variance","geometry","peaks","swapped","neutral")})
    a=bool(d["accepted"])
    C.save(F.OUT/ds/"formal.json",dict(dataset=ds,development_only=True,lock=C.sha(lock),
            advance_gc10=ds=="neu" and a,decision=d,budget=meta["budget"],
            files=C.hashes([F.OUT/ds/(role+".json") for role in R.ROLES])))
    print(ds,d["primary"],d["independent"],d["accepted"],flush=True)

def cross():
    before=F.OUT/"neu/formal.json"
    assert C.load(before)["advance_gc10"]
    ds="gc10"
    refs=[R.ref(ds,"best","r0",s) for s in C.SEEDS]
    from scripts.metrics import group_metrics
    from statistics import stdev
    v=[C.readgz(p) for p in refs]
    scores=[100*group_metrics(r,"slender")[0]["weighted_ap"] for r in v]
    means=[100*group_metrics(r,"all")[0]["macro_ap"] for r in v]
    deps=[C.FOLDS[ds],C.ROOT/"reports/contour_gc/跨库预设.md",C.ROOT/"scripts/contour_gc/partition.py",
          C.ROOT/"scripts/contour_gc/candidates.py",C.ROOT/"configs/gc10.yaml",before,Path(__file__),F.NEU,*refs]
    for k in range(3):
        for mode in ("inner","student"):
            h=C.R/f"nested_{ds}_{mode}{k}"
            deps.extend(h/p for p in ("record.json","membership.json","weights/last.pt"))
    C.lock(F.OUT/ds/"pre.json",deps,seeds=C.SEEDS,margin=stdev(scores),slender=scores,all=means,
          threshold=np.mean(scores)+stdev(scores),all_min=np.mean(means),non_weld_required=True)
if __name__=="__main__":
    R.init()
    action=sys.argv[1]
    if action=="probe":print(cost("neu",0))
    elif action=="cross":cross()
    elif action=="lock":lock(sys.argv[2])
    elif action in ("run","verify"):study(sys.argv[2],action=="verify")
    else:raise ValueError(action)
