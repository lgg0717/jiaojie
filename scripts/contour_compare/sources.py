"""Forensic check limited to the four development partitions, no changes to membership or primary scores."""
import os
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import cv2
import numpy as np
import yaml
from scripts.crossfit.folds import ROOT,read_json,digest,standard,put
from scripts.support import source_id

OUT=ROOT/"reports/contour_compare"
CFG=ROOT/"configs/crossfit/neu.yaml"


def split(ds,part):
    assert ds in ("neu","gc10") and part in (("train","val") if ds=="neu" else ("train","valid"))
    base=ROOT/"data"/ds
    cfg=yaml.safe_load((ROOT/f"configs/{ds}.yaml").read_text("utf-8-sig"))
    assert Path(cfg["path"]).resolve()==base and cfg["train"]=="images/train" and "test" not in cfg
    result={};lines=[];thumbs=[]
    prior=read_json(ROOT/"reports/contour_gc/folds.json")["images"] if ds=="gc10" and part=="train" else {}
    for f in sorted((base/"images"/part).glob("*.jpg")):
        assert f.resolve()==f
        label=base/"labels"/part/(f.stem+".txt")
        count=sum(bool(x.strip()) for x in label.read_text("utf8").splitlines())
        data=np.fromfile(f,np.uint8)
        raw=sha256(data).hexdigest()
        lines.append(f"{f.name}:{raw}:{digest(label)}:{count}")
        bgr=cv2.imdecode(data,cv2.IMREAD_COLOR)
        assert bgr.shape==((200,200,3) if ds=="neu" else (1000,2048,3))
        decoded=sha256(bgr).hexdigest()
        if prior: assert prior[f.name]["pixels"]==decoded
        if ds=="neu":
            gray=cv2.imdecode(data,cv2.IMREAD_GRAYSCALE)
            thumbs.append(cv2.resize(gray,(40,40),interpolation=cv2.INTER_AREA))
        result[f.name]=dict(raw=raw,pixels=decoded,source=source_id(ds,f.name),boxes=count)
    key=sha256("\n".join(lines).encode()).hexdigest()
    assert key==read_json(ROOT/"evidence/baseline.json")["splits"][f"{ds}_{part}"]["split_manifest_sha256"]
    return result,np.asarray(thumbs,np.float32),key


def near(a,b,first,second):
    cfg=yaml.safe_load(CFG.read_text("utf-8-sig"))["grouping"]
    s=cfg["thumbnail"]
    assert s==40
    ga=a-np.stack([cv2.GaussianBlur(x,(5,5),1.1) for x in a])
    gb=b-np.stack([cv2.GaussianBlur(x,(5,5),1.1) for x in b])
    pairs={}
    r=cfg["shifts"]
    for dx in range(-r,r+1):
        for dy in range(-r,r+1):
            u=(slice(None),slice(max(0,-dy),min(s,s-dy)),slice(max(0,-dx),min(s,s-dx)))
            v=(slice(None),slice(max(0,dy),min(s,s+dy)),slice(max(0,dx),min(s,s+dx)))
            m=standard(a[u])@standard(b[v]).T
            j,k=np.where(m>=cfg["min_ncc"])
            if not len(j): continue
            h=(standard(ga[u][j])*standard(gb[v][k])).sum(1)
            for i,q,c in zip(j,k,h,strict=True):
                if c<cfg["highpass_ncc"]: continue
                key=(first[i],second[q])
                if key not in pairs or c>pairs[key]["highpass"]:
                    pairs[key]=dict(train=first[i],val=second[q],dx=dx,dy=dy,pixels=float(m[i,q]),highpass=float(c))
    return list(pairs.values())


def investigate(ds):
    t,x,tk=split(ds,"train")
    v,y,vk=split(ds,"val" if ds=="neu" else "valid")
    result=dict(dataset=ds,files={p.relative_to(ROOT).as_posix():digest(p) for p in
        (Path(__file__),CFG,OUT/"敏感性检查.md",ROOT/"scripts/support.py",ROOT/"scripts/crossfit/folds.py")},
        train=tk,validation=vk,train_count=len(t),val_count=len(v),shared={})
    for key in ("raw","pixels","source"):
        first=defaultdict(list);second=defaultdict(list)
        for n,x1 in t.items(): first[x1[key]].append(n)
        for n,x2 in v.items(): second[x2[key]].append(n)
        joint=sorted(first.keys()&second.keys())
        result["shared"][key]=dict(count=len(joint),train=len(first),val=len(second),
            shared_val_images=sum(len(second[k]) for k in joint),
            shared_val_boxes=sum(v[n]["boxes"] for k in joint for n in second[k]),
            pairs={k:dict(train=first[k],val=second[k]) for k in joint})
    if ds=="neu": result["near"]=near(x,y,list(t),list(v))
    put(OUT/f"{ds}_source_audit.json",result)
    print(ds,{k:(a["count"],a["shared_val_images"],a["shared_val_boxes"]) for k,a in result["shared"].items()},
          len(result["near"]) if ds=="neu" else "no near search",flush=True)


if __name__=="__main__":
    assert __debug__ and Path.cwd()==ROOT
    cv2.setNumThreads(1)
    for name in ("neu","gc10"): investigate(name)
