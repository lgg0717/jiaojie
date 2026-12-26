"""Independent provenance check for fitted interval heads. Does not train or change archived files."""
from scripts.steel_v3 import pair_fit as T
from scripts.steel_v3.pair_fit import C,B,M,OUT,RUN,LOCK
from pathlib import Path
import numpy as np,torch,hashlib,sys
from datetime import datetime
from math import ceil

def verify_samples(ds,k):
    digest=hashlib.sha256()
    nreal=nsyn=0
    seen=[];paths=[]
    for j in range(3):
        if j==k:continue
        ns,o,p=B.obs(ds,k,j)
        paths.extend([p,p.parent/"receipt.json"])
        seen+=ns
        rng=np.random.default_rng(B.SEED+j)
        ann=C.labels(ds,ns)
        for i,n in enumerate(ns):
            v=B.items(ann[i],o,i,rng)
            if v is None:v=np.empty((0,11),np.float32)
            assert np.isfinite(v).all() and v.shape[1]==11
            real=v[:,10].astype(bool)
            assert int((~real).sum())==len(ann[i]["targets"])*6
            assert np.all(v[:,9]>0) and np.all(v[~real,9]==1)
            assert abs(v[real,9].sum()/8-round(float(v[real,9].sum()/8)))<.0001
            nreal+=int(real.sum());nsyn+=int((~real).sum())
            digest.update(n.encode());digest.update(v.tobytes())
    assert sorted(seen)==B.membership(ds,k)
    return dict(signature=digest.hexdigest(),images=len(seen),real=nreal,synthetic=nsyn,count=nreal+nsyn,
          files=C.hashes(paths))

def main(ds,stage):
    T.init()
    T.check(ds,stage)
    out=[];evidence=[];total=0.;primary=0.
    for k in (range(3) if stage=="outer" else [None]):
        info=verify_samples(ds,k)
        first=None
        for s in (C.SEEDS if k is None else (912+k,)):
            for kind in M.TYPES:
                p=T.receipt(ds,k,s,kind)
                e=C.load(p)
                evidence.extend((p,p.with_suffix(".npz")))
                assert e["lock"]==C.sha(LOCK) and e["dataset"]==ds and e["sha"]==C.sha(p.with_suffix(".npz"))
                assert e["only_training"] and e["detector_frozen"] and e["seed"]==s and e["exclude"]==k
                for key in info:assert e["sampling"][key]==info[key]
                m=T.restore(ds,k,s,kind,"cpu")
                assert len(e["history"])==e["epochs"]==32
                if first is None:first=np.array(e["history"])[:,:4]
                np.testing.assert_array_equal(first,np.array(e["history"])[:,:4])
                for j,(ep,lr,n,steps,val) in enumerate(e["history"]):
                    assert ep==j+1 and n==info["count"] and steps==ceil(n/256) and np.isfinite(val)
                    assert lr==.00012+.5*(.002-.00012)*(1+np.cos(np.pi*j/31))
                assert datetime.fromisoformat(e["ended"])>datetime.fromisoformat(e["started"])
                assert e["seconds"]>0 and all(torch.isfinite(a).all() for a in m.state_dict().values())
                total+=e["seconds"]
                if kind=="paired":primary+=e["seconds"]
        out.append(dict(exclude=k,steps_per_head=int(first[:,3].sum()),**info))
    assert len(evidence)==42
    data=dict(dataset=ds,stage=stage,lock=C.sha(LOCK),heads=21,total_seconds=total,primary_seconds=primary,
              source_records=out,files=C.hashes([Path(__file__),LOCK,*evidence]))
    C.save(OUT/ds/f"audit_{stage}.json",data)
    print(ds,stage,len(evidence)//2,"verified, seconds",round(total,2),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
