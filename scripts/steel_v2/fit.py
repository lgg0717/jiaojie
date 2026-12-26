"""Train only from permitted OOF prediction tables. Store ordinary- and joint-supervision controls."""
from scripts.steel_v2 import common as C, screen as S, utility as U
from models.steel_v2 import native as N
import numpy as np
import sys
from pathlib import Path

OUT=C.OUT/"fit"
STORE=C.RUN/"fit"
LOCK=OUT/"lock.json"
NEST=C.ROOT/"reports/contour_nested"
CHOICE=U.OUT/"selection.json"
TYPES=("hit","ordinary")
DS=("gc10","neu")
def config():
    selected=C.load(CHOICE)
    C.check(selected["files"])
    assert selected["lock"]==C.sha(U.LOCK) and selected["training_only"]
    assert selected["common"]==["hit_w50_r2"] and set(selected["selected"].values())==set(selected["common"])
    assert C.load(S.OUT/"neu.json")["selected"]=="geometry_w50_r2"
    for ds in DS:
        a=C.load(U.OUT/f"{ds}.json")["arms"][selected["selected"][ds]]
        assert a["blend"]==.5 and a["ratio"]==2 and a["method"]=="geometry" and all(a["conditions"].values())
    return dict(method="geometry",weight=.5,ratio=2,min_score=.008,limit=24)

def sources():
    return {**U.sources(),**C.hashes([Path(__file__),U.LOCK,CHOICE,NEST/"membership.json",
        NEST/"training_lock.json",NEST/"capture_lock.json",NEST/"analysis_lock.json",
        C.ROOT/"scripts/contour_nested/score.py",C.ROOT/"scripts/contour_nested/capture.py",
        C.ROOT/"scripts/bootstrap.py",C.SNAPSHOT,*[U.OUT/f"{ds}.json" for ds in DS]])}

def checked():
    z=C.load(LOCK)
    assert z["files"]==sources() and z["config"]==config()
    return z

def path(ds,hold):
    assert ds in DS and hold in (0,1,2,None)
    return STORE/ds/("full" if hold is None else f"exclude{hold}")

def load(ds,kind="hit",hold=None):
    assert kind in TYPES
    d=path(ds,hold)
    z=C.load(d/"fit.json")
    assert z["lock"]==C.sha(LOCK) and z["excludes"]==hold and z["dataset"]==ds
    assert z["trees"][kind]==C.sha(d/(kind+".npz"))
    with np.load(d/(kind+".npz"),allow_pickle=False) as f:return dict(f)

def data_for(ds,hold):
    parts=list(range(3)) if hold is None else [i for i in range(3) if i!=hold]
    table=C.load(C.FOLDS[ds])["images"]
    entries={};files=[];labels=set()
    for i in parts:
        for v in S.VIEWS:
            kind="teacher" if hold is None else "inner"
            trained=i if hold is None else next(j for j in parts if i!=j)
            a=S.features(ds,i,v,"geometry",kind,trained)
            p=a["path"]
            files.append(p)
            if hold is not None:
                assert trained!=hold!=i and i!=trained
                m=C.load(p.parent/"receipt.json")
                assert m["lock"]==C.sha(NEST/"capture_lock.json")
                folder=C.R/f"nested_{ds}_inner{trained}"
                assert m["model"]==C.sha(folder/"weights/last.pt")
                assert C.load(folder/"membership.json")["train"]==sorted(t for t,q in table.items() if q["fold"]==trained)
                assert C.load(folder/"record.json")["lock"]==C.sha(NEST/"training_lock.json")
                files.extend([p.parent/"receipt.json",folder/"membership.json",folder/"record.json",folder/"weights/last.pt"])
            labels.update(f["name"] for f in a["y"])
            entries[i,v]=a
    assert sorted(labels)==sorted(n for n,t in table.items() if t["fold"] in parts)
    ids={table[t]["cluster"] for t in labels}
    assert not ids.intersection(table[t]["cluster"] for t in table if t not in labels)
    return entries,files,len(labels)

def fit(ds,hold):
    checked()
    d=path(ds,hold)
    items,files,n=data_for(ds,hold)
    cache={};trees={};detail={}
    for tag,f in zip(TYPES,[U.fit,S.train],strict=True):
        forest=f(ds,items,cache)
        C.save_np(d/(tag+".npz"),**forest)
        trees[tag]=C.sha(d/(tag+".npz"))
        detail[tag]={k:S.F.validate(S.F.read(forest,k)) for k in ("box","score")}
    z=dict(training_only=True,dataset=ds,excludes=hold,lock=C.sha(LOCK),images=n,files=C.hashes(files),
        counts={f"{i}_{v}":dict(usable=len(a["ok"]),position=a["ok"].sum()) for (i,v),a in items.items()},
        trees=trees,detail=detail)
    C.save(d/"fit.json",z)
    C.save(OUT/ds/(d.name+".json"),dict(z,receipt=C.sha(d/"fit.json")))
    for tag in TYPES:load(ds,tag,hold)
    print(C.stamp(),ds,hold,n,trees,flush=True)

def native_test(ds):
    checks={};n=boxes=adjusted=0
    checked()
    for k in range(3):
        a,y,_,p=S.read(ds,k,"original",photo=False)
        checks.update(C.hashes([p]))
        for tag in TYPES:
            f=path(ds,None)/(tag+".npz")
            trees=load(ds,tag)
            kernel=N.Kernel(trees)
            checks.update(C.hashes([f]))
            for z in range(0,len(y),32):
                rows=a[z:z+32]
                ref=S.E.infer(rows,C.WINDOW[ds],None,trees,2,.5)
                for x,target in zip(rows,ref,strict=True):
                    actual=kernel.process(x,C.WINDOW[ds],2,.5)
                    np.testing.assert_array_equal(actual,target)
                    n+=1;boxes+=len(actual)
                    adjusted+=int((x[:24,4]>=.008).sum())
    assert n=={"neu":2592,"gc10":3680}[ds]
    checks.update(C.hashes([Path(N.__file__),N.SOURCE,N.dest()/"build.json",N.dest()/N.LIB]))
    C.save(OUT/ds/"train_native.json",dict(lock=C.sha(LOCK),two_targets=True,images=n,boxes=boxes,eligible=adjusted,
                                            files=checks,exact=True))
    print(ds,n,boxes,adjusted,"native exact",flush=True)

if __name__=="__main__":
    C.guard()
    task=sys.argv[1]
    if task=="lock":
        assert not STORE.exists() and not any((NEST/d/"results.json").exists() for d in DS)
        C.lock(LOCK,[C.ROOT/k for k in sources()],config=config(),datasets=DS,trees=TYPES,only_train=True)
    else:
        assert task in ("full","nested","native","check")
        for ds in sys.argv[2:] or DS:
            if task in ("full","check"):fit(ds,None)
            if task in ("nested","check"):
                for k in range(3):fit(ds,k)
            if task in ("native","check"):native_test(ds)
