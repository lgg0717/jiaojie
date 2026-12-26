"""Formal development evaluation of paired strip integrals."""
from scripts.steel_v3 import gain_fit as T,gain_screen as H,reporting as R
from scripts.steel_v3.gain_fit import C,M,B,RUN,OUT,LOCK
from scripts.steel_v3.reporting import A,S,ST
from pathlib import Path
from ultralytics.nn.tasks import load_checkpoint
import numpy as np,torch,sys
from statistics import stdev

def lockfile(ds):return OUT/ds/"development_lock2.json"
def lock(ds):
    T.check(ds,"full")
    budget=T.P.estimate(ds)
    assert min(budget["reduction"])>=25
    files=[LOCK,OUT/ds/"screen.json",Path(__file__),*R.deps(ds),
           OUT.parent/"困难组核验约定.md",C.ROOT/"scripts/steel_v3/robust.py"]
    for s in C.SEEDS:
        for q in M.TYPES:
            p=T.receipt(ds,None,s,q)
            T.restore(ds,None,s,q,"cpu")
            t=C.load(p);C.check(t["sampling"]["files"])
            files.extend([p,p.with_suffix(".npz")])
    C.lock(lockfile(ds),files,dataset=ds,primary="best",precision="FP32",seeds=C.SEEDS,
           readouts=M.ARMS,comparison=R.BASE,cost=budget,off="student",primary_data="development only",
           seed_replicates=5000,auxiliary_count=0,precision_flags=T.P.flags(),batch=8)

@torch.inference_mode()
def generate(ds,role,s):
    ref=S.check_reference(ds,s,role);expected=S.as_rows(ref)
    path=A.P.checkpoint(ds,s,"flat",role)/f"weights/{role}.pt"
    assert C.sha(path)==ref["sha256"]
    net,ck=load_checkpoint(path,device="cuda:0",fuse=True)
    net.float().eval().requires_grad_(False)
    assert net.model[-1].dfl.mode=="span"
    heads={q:T.restore(ds,None,s,q) for q in M.TYPES}
    result={q:[] for q in M.ARMS}
    for j in range(0,len(expected),8):
        x=A.V.tensor([A.get(ds,a["name"]) for a in ref["frames"][j:j+8]],ds,"cuda:0")
        y=net(x)[0]
        raw=H.nms(y.clone())
        assert len(raw)==len(expected[j:j+8])
        assert all(q.shape[1]==6 and q.shape[0]>0 for q in raw)
        out=H.read_all(heads,y,x)
        if j==0:
            torch.testing.assert_close(out["full"],heads["gain"](y,x),rtol=0,atol=0)
        for q,z in out.items():
            assert z.isfinite().all() and (z[:,2:4]>0).all()
            result[q].extend(H.nms(z))
    for q in M.ARMS:
        dst=R.target(RUN,ds,role,s,q)
        R.save(dst,lockfile(ds),ref,result[q],f"gain_{ds}_{s}_{role}_{q}")
    print(C.stamp(),"generated from the same frozen checkpoint; raw FP32 replay tolerances recorded",ds,role,s,len(expected),flush=True)

def formal(ds,verify):
    T.check(ds,"full")
    lock=lockfile(ds)
    doc=C.load(lock);C.check(doc["files"])
    assert doc["dataset"]==ds and C.dumps(doc["cost"])==C.dumps(T.P.estimate(ds))
    assert doc["precision_flags"]==T.P.flags() and doc["batch"]==8
    for role in R.ROLES:
        if not verify:
            for s in C.SEEDS:generate(ds,role,s)
        cm=R.summary(OUT,RUN,lock,ds,role,M.ARMS)
        if role=="best":
            decision=R.decision(ds,cm,doc["cost"])
            decision["components"]={k:dict(vs_control=cm[k]["slender"]["value"],joint95=cm[k]["slender"]["joint95"])
                for k in M.ARMS if k!="full"}
    C.save(OUT/ds/"formal.json",dict(dataset=ds,development_only=True,lock=C.sha(lock),train=C.sha(LOCK),
        advance_gc10=(ds=="neu" and decision["accepted"]),decision=decision,cost=doc["cost"],
        files=C.hashes([OUT/ds/(r+".json") for r in R.ROLES])))
    print(ds,decision,flush=True)

def cross():
    gate=OUT/"neu/formal.json"
    assert C.load(gate)["advance_gc10"] and C.load(gate)["lock"]==C.sha(lockfile("neu"))
    ds="gc10"
    from scripts.metrics import group_metrics
    paths=[R.ref(ds,"best","r0",s) for s in C.SEEDS]
    records=[C.readgz(p) for p in paths]
    main=[100*group_metrics(q,"slender")[0]["weighted_ap"] for q in records]
    allcls=[100*group_metrics(q,"all")[0]["macro_ap"] for q in records]
    nonweld=[100*group_metrics(q,"slender")[0]["without_dominant"] for q in records]
    budget=T.P.estimate(ds)
    assert min(budget["reduction"])>=25 and len(main)==3
    files=[*T.deps(ds),gate,Path(__file__),*paths,LOCK,C.ROOT/"scripts/contour_gc/candidates.py",
           C.ROOT/"scripts/contour_gc/partition.py",C.ROOT/"reports/contour_gc/跨库预设.md"]
    C.lock(OUT/ds/"pre.json",files,seeds=C.SEEDS,slender=main,all=allcls,nonweld=nonweld,
        minimum_slender=np.mean(main)+stdev(main),margin=stdev(main),minimum_all=np.mean(allcls),
        requirement_nonweld_greater_than=np.mean(nonweld),cost=budget,arms=M.ARMS,comparison=R.BASE)
if __name__=="__main__":
    R.init();T.init()
    task=sys.argv[1]
    if task=="supplement":
        from scripts.steel_v3.robust import read
        d=sys.argv[2]
        assert d in C.NAMES
        read(d,T.STUDY,M.ARMS)
    elif task=="cross":cross()
    elif task=="lock":lock(sys.argv[2])
    elif task in ("run","verify"):formal(sys.argv[2],task=="verify")
    else:raise ValueError(task)
