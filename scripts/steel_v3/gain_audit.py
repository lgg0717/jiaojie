"""Cross-check all trained head receipts and re-execute the applicable raw predictions."""
from scripts.steel_v3 import gain_formal as G
from scripts.steel_v3.gain_formal import T,H,B,C,R,A,ST,M,OUT,RUN,LOCK
from pathlib import Path
import torch,sys,numpy as np,hashlib
def validate(ds,level,forward=False):
    T.init()
    formal=level=="full"
    assert level in ("outer","full")
    T.check(ds,level)
    record=OUT/ds/("formal.json" if formal else "screen.json")
    result=C.load(record);C.check(result["files"])
    deps=[Path(__file__),record,LOCK];jobs=[];coverage=[]
    duration=np.zeros(len(M.TYPES));unique=set()
    for i in range(3):
        s,k=(42+i,None) if formal else (912+i,i)
        ids=B.membership(ds,k)
        info=None
        for j,q in enumerate(M.TYPES):
            p=T.receipt(ds,k,s,q)
            t=C.load(p);T.restore(ds,k,s,q,"cpu")
            deps.extend([p,p.with_suffix(".npz")])
            assert t["only_training"] and t["detector_frozen"] and t["exclude"]==k and t["dataset"]==ds
            assert t["seconds"]>0 and t["sha"] not in unique
            unique.add(t["sha"])
            if info is None:
                info=t["sampling"];C.check(info["files"])
                assert info["count"]==info["synthetic"]+info["real"]
                assert info["images"]==len(ids)
            else:assert info==t["sampling"]
            n=info["count"]
            assert len(t["history"])==T.EPOCHS
            for epoch,(e,lr,number,batches,avg) in enumerate(t["history"],1):
                assert e==epoch and number==n and batches==(n+T.BATCH-1)//T.BATCH and 0<avg<1e6
                expected=.00012+.5*(.002-.00012)*(1+np.cos(np.pi*(epoch-1)/(T.EPOCHS-1)))
                assert lr==expected
            duration[j]+=t["seconds"]
            jobs.append(dict(seed=s,exclude=k,kind=q,n=n,history=C.sha(p),weights=t["sha"],
                  steps=sum(u[3] for u in t["history"]),seconds=t["seconds"]))
        coverage.append(info["signature"])
    if formal:
        assert len(set(coverage))==1
        C.check(C.load(G.lockfile(ds))["files"])
        for role in R.ROLES:
            C.check(C.load(OUT/ds/f"{role}.json")["files"])
            if forward:
                for s in C.SEEDS:G.generate(ds,role,s)
        G.formal(ds,True)
    else:
        assert len(set(coverage))==3
        if forward:
            t,pix=B.table(ds)
            for k in range(3):
                ns=B.L.split(ds,"student",k)["held"]
                H.capture(ds,k,ns,t,pix)
        H.run(ds,True)
    path=OUT/ds/f"receipts_{level}{'_replay' if forward else ''}.json"
    C.save(path,dict(level=level,forward=forward,files=C.hashes(deps),all_seconds=float(duration.sum()),
        seconds_by_kind=dict(zip(M.TYPES,duration,strict=True)),jobs=jobs,holdout_signatures=coverage))
    print(ds,level,forward,len(jobs),float(duration.sum()),C.sha(path),flush=True)
if __name__=="__main__":
    assert sys.argv[3] in ("replay","summary")
    validate(sys.argv[1],sys.argv[2],sys.argv[3]=="replay")
