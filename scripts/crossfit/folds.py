"""Freeze training-only predicted-box data generation and group highly similar training frames."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",OMP_NUM_THREADS="2")
from pathlib import Path
from hashlib import sha256
from collections import Counter, defaultdict
from datetime import datetime
import json
import sys

import cv2
import yaml
import numpy as np
from scripts.status import ROOT, RUNS, digest, read_json

OUT = ROOT / "reports/crossfit"
CFG = ROOT / "configs/crossfit/neu.yaml"
MANIFEST = OUT / "neu_folds.json"
BASE = ROOT / "data/neu"
LOCK = OUT / "study_lock.json"


def put(p, data):
    p.parent.mkdir(exist_ok=True,parents=True)
    payload=(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,sort_keys=True)+"\n").encode()
    if p.is_file():
        assert p.read_bytes() == payload, p
    else:
        with p.open("xb") as f: f.write(payload)


def cfg():
    c = yaml.safe_load(CFG.read_text("utf8"))
    assert c["dataset"] == "neu" and c["part"] == "train"
    assert c["folds"] == 3 and c["only_checkpoint"] == "last" and c["epochs"] == 100
    assert not c["test_access"] and not c["external_data"]
    assert c["training_seeds"] == [912,913,914] and c["source"] == "weights/yolo11n.pt"
    return c


def training_files():
    files=sorted((BASE/"images/train").glob("*.jpg"))
    assert len(files)==1296
    table=[]
    for f in files:
        txt=BASE/"labels/train"/(f.stem+".txt")
        assert f.resolve().parent==BASE/"images/train" and txt.resolve().parent==BASE/"labels/train"
        k=sum(bool(t.strip()) for t in txt.read_text("utf-8-sig").splitlines())
        table.append(f"{f.name}:{digest(f)}:{digest(txt)}:{k}")
    key=sha256("\n".join(table).encode()).hexdigest()
    assert key==read_json(ROOT/"evidence/baseline.json")["splits"]["neu_train"]["split_manifest_sha256"]
    return files,key


def standard(a):
    a=a.reshape(len(a),-1).astype(np.float32)
    a-=a.mean(1,keepdims=True)
    return a / np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)


def components(x,cfg,hashes):
    n,s,_=x.shape
    radius=cfg["shifts"]
    e=x-np.stack([cv2.GaussianBlur(j,(5,5),1.1) for j in x])
    parent=list(range(n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(i,j):
        i,j=sorted((root(i),root(j)))
        parent[j]=i
    first={}
    for i,key in enumerate(hashes):
        union(i,first.setdefault(key,i))
    edges=set()
    for dy in range(radius+1):
        for dx in range(-radius if dy else 0,radius+1):
            a=(slice(0,s-dy),slice(max(0,-dx),min(s,s-dx)))
            b=(slice(dy,s),slice(max(0,dx),min(s,s+dx)))
            m=standard(x[(slice(None),*a)]) @ standard(x[(slice(None),*b)]).T
            src,dst=np.where(m>=cfg["min_ncc"])
            ok=src!=dst
            src,dst=src[ok],dst[ok]
            for k in range(0,len(src),512):
                i,j=src[k:k+512],dst[k:k+512]
                r=(standard(e[(i,*a)])*standard(e[(j,*b)])).sum(1)
                for l,h in zip(i[r>=cfg["highpass_ncc"]],j[r>=cfg["highpass_ncc"]]):
                    union(int(l),int(h))
                    edges.add(tuple(sorted([int(l),int(h)])))
    return [root(i) for i in range(n)],len(edges)


def plan():
    cv2.setNumThreads(1)
    c=cfg()
    files,key=training_files()
    hashes=[]; thumbs=[]; counts=[]; thin=[]
    size=c["grouping"]["thumbnail"]
    for f in files:
        im=cv2.imread(str(f),cv2.IMREAD_GRAYSCALE)
        assert im.shape==(200,200)
        hashes.append(sha256(im.tobytes()).hexdigest())
        thumbs.append(cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA))
        z=np.fromstring((BASE/"labels/train"/(f.stem+".txt")).read_text("utf8"),sep=" ").reshape(-1,5)
        z=np.unique(z,axis=0)
        wh=z[:,3:]*200
        counts.append(np.bincount(z[:,0].astype(int),minlength=6))
        thin.append(int((wh.max(1)>=4*wh.min(1)).sum()))
    groups,edge_count=components(np.array(thumbs,np.float32),c["grouping"],hashes)
    sets=defaultdict(list)
    for i,g in enumerate(groups): sets[g].append(i)
    strata=defaultdict(list)
    for g,idx in sets.items():
        k=(int(np.sum([counts[i] for i in idx],axis=0).argmax()),any(thin[i] for i in idx))
        strata[k].append(g)
    rng=np.random.default_rng(c["split_seed"])
    fold={}; totals=np.zeros(3,dtype=int)
    for k in sorted(strata):
        sizes=np.zeros_like(totals)
        seq=strata[k]
        rng.shuffle(seq)
        for g in sorted(seq,key=lambda j:-len(sets[j])):
            f=int(min(rng.permutation(3),key=lambda j:(sizes[j],totals[j])))
            fold[g]=f
            sizes[f]+=len(sets[g]);totals[f]+=len(sets[g])
    by_name={p.name:dict(fold=fold[groups[i]],cluster=groups[i],pixels=hashes[i]) for i,p in enumerate(files)}
    summary=[]
    for k in range(3):
        ids=[i for i,g in enumerate(groups) if fold[g]==k]
        summary.append(dict(fold=k,images=len(ids),clusters=len(set(groups[i] for i in ids)),
                            boxes=np.sum([counts[i] for i in ids],axis=0).tolist(),slender=sum(thin[i] for i in ids)))
        assert 400<=len(ids)<=464
    print("edges",edge_count,"groups",len(sets),"largest",max(map(len,sets.values())),summary,flush=True)
    put(MANIFEST,dict(config=digest(CFG),script=digest(Path(__file__)),data=key,images=by_name,summary=summary,
                      identical=len(files)-len(set(hashes)),ncc_pairs=edge_count,clusters=len(sets),largest=max(map(len,sets.values()))))


def inputs():
    c=cfg()
    paths=[CFG,MANIFEST,OUT/"训练内预设.md",Path(__file__),ROOT/c["base"],ROOT/"configs/neu.yaml",
           ROOT/c["source"],ROOT/"models/steel.py",ROOT/"scripts/train.py",ROOT/"scripts/status.py",
           ROOT/"scripts/crossfit/trial.py",ROOT/"scripts/crossfit/__init__.py",ROOT/"evidence/baseline.json"]
    assert digest(ROOT/c["source"])==read_json(ROOT/"evidence/baseline.json")["weights"][c["source"]]
    paths += [ROOT/".venv/Lib/site-packages/ultralytics"/p for p in ("data/base.py","data/dataset.py",
              "engine/trainer.py","models/yolo/detect/train.py","nn/modules/head.py","data/augment.py","utils/loss.py")]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def check():
    files,key=training_files()
    rows=read_json(MANIFEST)
    assert rows["config"]==digest(CFG) and rows["script"]==digest(Path(__file__)) and rows["data"]==key
    assert {p.name for p in files}==set(rows["images"])
    for col in ("pixels","cluster"):
        found={}
        for a in rows["images"].values():
            assert a["fold"]==found.setdefault(a[col],a["fold"])
    assert sum(x["slender"] for x in rows["summary"])==559
    assert set(x["fold"] for x in rows["images"].values())=={0,1,2}
    return rows["images"]


def verify():
    plan=read_json(LOCK)
    assert plan["files"]==inputs() and plan["training_only"] and plan["order"]==[0,1,2]
    return check()


if __name__=="__main__":
    assert sys.dont_write_bytecode and __debug__ and Path.cwd()==ROOT
    action=sys.argv[1]
    if action=="plan":
        plan()
        check()
    elif action=="lock":
        check()
        assert not LOCK.exists() and not any((RUNS/f"cf_neu_fold{k}").exists() for k in range(3))
        put(LOCK,dict(files=inputs(),training_only=True,order=[0,1,2],time=datetime.now().astimezone().isoformat()))
        print(digest(LOCK))
    else:
        assert action=="verify"
        print(len(verify()))
