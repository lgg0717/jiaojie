"""Nested source check on train only. Precommitted detector and arm identifiers, no validation import."""
from scripts.steel_v2 import common as C, fit as T
from scripts.steel_v2.screen import E,P
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys

OUT=C.OUT/"confirm"
STORAGE=C.RUN/"confirm"
LOCK=OUT/"lock.json"
ARMS=("teacher","student","joint","ordinary","no_priority","priority_only","move","rank","teacher_joint")
ORDER=("slender","slender_without_dominant","all","all_without_dominant","other")
def sources():
    return {**T.sources(),**C.hashes([Path(__file__),T.LOCK,C.OUT/"研究约定.md",
              *[T.OUT/ds/"full.json" for ds in T.DS]])}

def predict(ds,rows,banks):
    window=C.WINDOW[ds]
    t=E.corrections(rows,window,None,banks["hit"])
    u=E.corrections(rows,window,None,banks["ordinary"])
    if t[1] is not None:np.testing.assert_array_equal(t[1][0],u[1][0])
    return dict(joint=E.apply(rows,window,t,2,.5),
                ordinary=E.apply(rows,window,u,2,.5),
                no_priority=E.apply(rows,window,t,1,.5),
                priority_only=[P.process(a,window,2) for a in rows],
                move=E.apply(rows,window,t,1,0.),
                rank=E.apply(rows,window,t,2,.5,move=False))

def fold(ds,k):
    data={}
    paths=[]
    for kind in ("teacher","student"):
        rows,y,_,p=T.S.read(ds,k,"original",kind,photo=False)
        data[kind]=rows
        paths.append(p)
        if kind=="student":
            m=C.load(p.parent/"receipt.json")
            assert m["lock"]==C.sha(T.NEST/"capture_lock.json")
            src=C.R/f"nested_{ds}_student{k}"
            assert m["model"]==C.sha(src/"weights/last.pt")
            assert C.load(src/"record.json")["lock"]==C.sha(T.NEST/"training_lock.json")
            paths.extend([src/"record.json",src/"weights/last.pt",p.parent/"receipt.json"])
    banks={tag:T.load(ds,tag,k) for tag in T.TYPES}
    f=T.path(ds,k)/"fit.json"
    assert C.load(f)["excludes"]==k
    C.check(C.load(f)["files"])
    paths.extend([f,*[T.path(ds,k)/(tag+".npz") for tag in T.TYPES]])
    for i in range(0,len(y),32):
        for n,a in predict(ds,data["student"][i:i+32],banks).items():
            data.setdefault(n,[]).extend(a)
        data.setdefault("teacher_joint",[]).extend(predict(ds,data["teacher"][i:i+32],banks)["joint"])
    assert set(data)==set(ARMS)
    return data,y,paths

def evaluate(ds):
    from scripts.contour_nested import score
    assert C.load(LOCK)["files"]==sources() and T.checked()
    reference=C.load(T.NEST/ds/"results.json")
    assert reference["training_only"] and reference["lock"]==C.sha(T.NEST/"analysis_lock.json")
    names,counts,sizes=score.samples(ds)
    assert len(counts)==5001 and len(names)==len(set(names))
    paths=[T.NEST/ds/"results.json"]
    folds=[];all_rows=defaultdict(list);labels=[]
    for k in range(3):
        predictions,y,files=fold(ds,k)
        paths.extend(files);labels.extend(y)
        info={}
        for arm,rows in predictions.items():
            info[arm]=score.evaluate(C.record(ds,y,rows))[0]["score"]
            all_rows[arm].extend(rows)
        folds.append(info)
        print(ds,k,{a:round(v["slender_without_dominant"],3) for a,v in info.items()},flush=True)
    pooled={};curves={};files={}
    for arm in ARMS:
        rows=all_rows.pop(arm)
        r=C.record(ds,labels,rows)
        assert [t["name"] for t in r["frames"]]==names
        pool,y=score.evaluate(r,counts)
        pooled[arm]=pool
        curves[arm]=y
        if arm in ("teacher","student"):
            ref=reference["pooled"]["off" if arm=="student" else "teacher"]["score"]
            assert all(abs(v-ref[key])<1.e-8 for key,v in pool["score"].items())
        path=STORAGE/ds/f"{arm}.npz"
        C.save_np(path,names=np.array([f["name"] for f in labels]),rows=np.concatenate(rows),
                  lengths=np.array([len(z) for z in rows],np.int32),**y)
        files.update(C.hashes([path]))
        print(ds,arm,[round(pool["score"][q],3) for q in ORDER],flush=True)
    comparisons={a+"_minus_"+b:score.difference(curves[a],curves[b]) for a in ("joint","ordinary")
                 for b in ARMS if a!=b}
    passes={}
    for arm in ("joint","ordinary"):
        m=comparisons[arm+"_minus_teacher"]
        passes[arm]=all(m[q]["delta"]>0 for q in ("all","slender_without_dominant"))
    ok=passes["joint"]
    C.save(OUT/f"{ds}.json",dict(only_train=True,lock=C.sha(LOCK),sources=C.hashes(paths),files=files,folds=folds,
        counts=sizes,pooled=pooled,comparisons=comparisons,passes=passes,continue_joint=ok))
    print(ds,"continue_joint",ok,flush=True)

if __name__=="__main__":
    C.guard()
    if sys.argv[1:]==["lock"]:
        assert not any((T.NEST/d/"results.json").exists() for d in T.DS)
        C.lock(LOCK,[C.ROOT/q for q in sources()],arms=ARMS,only_train=True,inputs=T.config(),weights="last")
    else:
        assert sys.argv[1] in ("run","verify")
        for ds in sys.argv[2:] or T.DS:
            assert ds in T.DS
            if sys.argv[1]=="verify":assert (OUT/f"{ds}.json").exists()
            evaluate(ds)
