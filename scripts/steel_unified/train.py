"""Nesting, training and selection for the same compact readout on both development datasets."""
from scripts.steel_v2 import common as C,screen as S,fit as T
from scripts.contour_nested import study as N
from models.steel_unified import read as U
from models.contour_fast import native as K
from collections import defaultdict
from pathlib import Path
import sys,torch,cv2,numpy as np
OUT=C.ROOT/"reports/steel_unified"
RUN=C.R/"steel_unified"
LOCK=OUT/"train_lock.json"
PLAN=OUT/"统一预设.md"
DS=("neu","gc10")
GRID=[(r,w) for r in (2,3,4) for w in (.5,.75)]
def axis(ds,s):
    return N.prior_files(ds,s,"aligned")[0] if s in range(3) else C.R/f"contour_packages/{ds}_s{s}_best/axis.npz"
def folder(ds,s):
    return RUN/ds/("nested" if s in range(3) else "full")/f"s{s}"
def inputs():
    files=[Path(__file__),Path(U.__file__),Path(K.__file__),K.CPP,K.files(),PLAN,T.LOCK,N.LOCK,
           Path(N.__file__),Path(U.axis.__file__),Path(U.features.__file__),Path(U.readout.__file__)]
    for ds in DS:
        files.append(C.OUT/f"confirm/{ds}.json")
        for k in range(3):
            files.extend(N.prior_files(ds,k,"aligned"))
        for s in C.SEEDS:
            p=axis(ds,s)
            assert C.sha(p)==C.load(p.parent/"manifest.json")["files"]["axis.npz"]
            files.extend([p,p.parent/"manifest.json"])
    return {**T.sources(),**C.hashes(files)}
def get(ds,s):
    return N.prior(ds,s,"aligned") if s in range(3) else U.readout.load_axis(axis(ds,s))
def train(ds,s):
    hold=s if s in range(3) else None
    items,files,n=T.data_for(ds,hold)
    kernel=K.Kernel()
    net=get(ds,s)
    for (k,v),a in items.items():
        names=C.load(C.CAND[ds]/f"fold{k}.json")["held"]
        assert [z["name"] for z in a["y"]]==names
        with np.load(a["path"],allow_pickle=False) as t:im=t["image"]
        assert im.shape==(len(names),200,200)
        x=a["stack"]
        z=np.concatenate([U.measure(x[i:i+8],C.WINDOW[ds],im[i:i+8],net,kernel) for i in range(0,len(x),8)])
        assert np.array_equal(np.column_stack(np.nonzero(x[:,:,4]>=U.E.MIN)),a["ij"])
        a["g"]=U.enrich(a["g"],z)
    t=S.train(ds,items)
    root=folder(ds,s)
    C.save_np(root/"trees.npz",**t)
    C.save(root/"fit.json",dict(only_train=True,seed=s,held=hold,images=n,lock=C.sha(LOCK),
            dataset=ds,files=C.hashes(files+[axis(ds,s),root/"trees.npz"]),
            metadata={k:U.forest.validate(U.forest.read(t,k)) for k in ("box","score")}))
    print(C.stamp(),ds,s,n,"fit",flush=True)
    return net,t
def nested(ds):
    kernel=K.Kernel()
    gt=[];pred=defaultdict(list)
    expected=C.load(C.OUT/f"confirm/{ds}.json")
    assert expected["only_train"]
    C.check(expected["sources"])
    for k in range(3):
        net,t=train(ds,k)
        a,y,im,path=S.read(ds,k,"original","student")
        assert C.sha(path)==expected["sources"][path.relative_to(C.ROOT).as_posix()]
        gt.extend(y)
        pred["student"].extend(a)
        for j in range(0,len(a),8):
            rows=a[j:j+8];win=C.WINDOW[ds]
            u=U.update(rows,win,im[j:j+8],net,t,kernel)
            for r,w in GRID:
                pred[f"r{r}w{int(w*100)}"].extend(U.E.apply(rows,win,u,r,w))
    result={}
    anchor=expected["pooled"]["teacher"]["score"]
    for key,v in pred.items():
        z=S.metrics(ds,gt,v)
        result[key]=z
        print(ds,key,{q:round(val,4) for q,val in z.items()},flush=True)
    for q in ("slender","all","other"):
        assert abs(result["student"][q]-expected["pooled"]["student"]["score"][q])<1e-7
    C.save(OUT/ds/"nested.json",dict(only_train=True,source=C.sha(LOCK),student_reference=C.sha(C.OUT/f"confirm/{ds}.json"),
            files=C.hashes([folder(ds,k)/"fit.json" for k in range(3)]),teacher=anchor,table=result))
def select():
    tables={};gates={}
    choices={f"r{r}w{int(w*100)}":dict(ratio=r,blend=w) for r,w in GRID}
    for d in DS:
        a=C.load(OUT/d/"nested.json")
        assert a["only_train"] and a["source"]==C.sha(LOCK)
        C.check(a["files"])
        base=a["teacher"];table=a["table"]
        tables[d]=table
        gates[d]={k:(z["slender"]>base["slender"] and z["all"]>base["all"] and
             z["residual"]>base["slender_without_dominant"] and z["other"]>=table["student"]["other"]-1.5)
             for k,z in table.items() if k in choices}
    valid=[k for k in choices if all(gates[d][k] for d in DS)]
    finalists=[];chosen=None
    if valid:
        finalists=[k for k in valid if all(t[k]["all"]>=max(t[j]["all"] for j in valid)-.65 for t in tables.values())]
    if finalists:
        g=tables["gc10"]
        top=max(g[j]["residual"] for j in finalists)
        chosen=min([k for k in finalists if g[k]["residual"]>=top-.1],
                    key=lambda k:(-sum(t[k]["all"] for t in tables.values()),choices[k]["ratio"],choices[k]["blend"]))
    data=dict(only_train=True,lock=C.sha(LOCK),files=C.hashes([OUT/d/"nested.json" for d in DS]),
              gates=gates,valid=valid,finalists=finalists,chosen=chosen,config=choices.get(chosen))
    C.save(OUT/"choice.json",data)
    print(C.stamp(),data,flush=True)
    return data["config"]
def init():
    C.guard();torch.set_num_threads(2);cv2.setNumThreads(1)
if __name__=="__main__":
    init()
    task=sys.argv[1]
    if task=="lock":
        assert not RUN.exists()
        C.lock(LOCK,[C.ROOT/t for t in inputs()],training_only=True,grid=GRID,shared=True)
    else:
        assert C.load(LOCK)["files"]==inputs()
        if task=="screen":
            for ds in DS:nested(ds)
            select()
        elif task=="full":
            assert select()
            for ds in DS:
                for s in C.SEEDS:train(ds,s)
        else:raise ValueError(task)
