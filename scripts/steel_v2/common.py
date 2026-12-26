"""Minimal dependencies and file checks for the new, separate study."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                  YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",YOLO_VERBOSE="false")
from pathlib import Path
import sys, hashlib, json, gzip
from datetime import datetime
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"reports/steel_v2"
RUN = ROOT/"runs/steel_v2"
R = ROOT/"runs"
SNAPSHOT = ROOT/"reports/frozen_contour_v1.json"
SEEDS = (42,43,44)
WINDOW = {"neu":(16,16,656,656), "gc10":(16,19,656,332)}
RAW = {"neu":(200,200),"gc10":(1000,2048)}
SHAPE = {"neu":(672,672),"gc10":(352,672)}
NAMES = {"neu":"crazing patches inclusion pitted_surface rolled-in_scale scratches".split(),
         "gc10":"crease crescent_gap inclusion oil_spot punching_hole rolled_pit silk_spot waist_folding water_spot welding_line".split()}
CAND = {"neu":R/"cf_candidates", "gc10":R/"contour_gc_candidates"}
FOLDS = {"neu":ROOT/"reports/crossfit/neu_folds.json","gc10":ROOT/"reports/contour_gc/folds.json"}
BASE = {"neu":(2591010,6504960000),"gc10":(2591790,6509260800)}
COMPACT = {"neu":(1863714,4788992000),"gc10":(1864494,4793292800)}

def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def load(path):
    return json.loads(Path(path).read_text("utf-8-sig"))

def readgz(path):
    with gzip.open(path,"rt",encoding="utf8") as f:return json.load(f)

def jsonable(z):
    if isinstance(z,np.ndarray): return z.tolist()
    if isinstance(z,np.generic): return z.item()
    if isinstance(z,Path): return z.relative_to(ROOT).as_posix()
    raise TypeError(type(z))

def dumps(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2,default=jsonable)

def save(path,obj):
    data=dumps(obj)+"\n"
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(data)
    assert path.read_text("utf8")==data,path

def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def hashes(seq):
    return {Path(p).relative_to(ROOT).as_posix():sha(p) for p in seq}

def check(index):
    for p,h in index.items(): assert sha(ROOT/p)==h,p

def lock(dest,paths,**settings):
    assert not dest.exists()
    save(dest,dict(created=stamp(),files=hashes(paths),**settings))
    print(dest,sha(dest),flush=True)

def save_np(path,**kwargs):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.is_file():
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(kwargs)
            for k,v in kwargs.items():np.testing.assert_array_equal(z[k],v)
    else:
        with path.open("xb") as f:np.savez_compressed(f,**kwargs)

def training_obs(ds,k,kind="teacher",view="original",keys=("native","count","window"),inner=None):
    assert ds in CAND and k in range(3) and view in ("original","fliplr")
    if kind=="teacher":
        p=CAND[ds]/f"fold{k}_{view}.npz"
        m=load(CAND[ds]/f"fold{k}.json")
        assert sha(p)==m["outputs"][view]
        names=m["held"]
    else:
        assert kind in ("student","inner")
        i=k if kind=="student" else inner
        assert i in range(3) and (i==k)==(kind=="student")
        folder=R/f"contour_nested_candidates/{ds}/{kind}{i}_on{k}"
        m=load(folder/"receipt.json")
        names=m["images"]
        assert m["source"]==i and m["target"]==k and m["mode"]==kind
        assert not set(load(R/f"nested_{ds}_{kind}{i}/membership.json")["train"]).intersection(names)
        if kind=="student" and view=="fliplr":
            p=R/f"contour_match/{ds}/hold{k}/fliplr.npz"
            t=load(p.with_suffix(".json"))
            assert names==t["names"] and sha(p)==t["digest"] and m["model"]==t["model"]
        else:
            p=folder/(view+".npz")
            assert sha(p)==m["files"][view]
    table=load(FOLDS[ds])["images"]
    assert sorted(n for n,t in table.items() if t["fold"]==k)==names
    with np.load(p,allow_pickle=False) as a:obs={q:a[q] for q in keys}
    if "window" in obs:assert np.all(obs["window"]==WINDOW[ds])
    assert all(len(t)==len(names) for t in obs.values())
    return names,obs,p

def labels(ds,names,mirror=False):
    assert ds in NAMES
    base=ROOT/"data"/ds/"labels/train"
    window=WINDOW[ds]
    factor=np.subtract(window[2:],window[:2])
    wh=RAW[ds][::-1]
    table=load(FOLDS[ds])["images"]
    out=[]
    for n in names:
        p=base/(n[:-4]+".txt")
        assert p.resolve().parent==base and n in table
        q=np.fromstring(p.read_text("utf-8-sig"),sep=" ").reshape(-1,5)
        if ds=="neu":
            q=q[np.sort(np.unique(q,axis=0,return_index=True)[1])]
        if mirror:q[:,1]=1.-q[:,1]
        xy=q[:,1:3]*factor+window[:2];hw=q[:,3:]*factor*.5
        out.append(dict(name=n,source=table[n].get("coil",n),size=list(RAW[ds]),shape=list(SHAPE[ds]),
                        truth=np.column_stack((xy-hw,xy+hw)).astype(np.float32).tolist(),
                        targets=(q*[1,*wh,*wh]).tolist()))
    return out

def iou(a,b):
    t=np.asarray(a,np.float32).reshape(-1,4);p=np.asarray(b,np.float32).reshape(-1,4)
    e=np.maximum(0.,np.minimum(t[:,None,2:],p[None,:,2:])-np.maximum(t[:,None,:2],p[None,:,:2])).prod(2)
    union=(t[:,2:]-t[:,:2]).prod(1)[:,None]+(p[:,2:]-p[:,:2]).prod(1)[None,:]-e
    return e/(union+1e-7)

def record(ds,y,rows):
    frames=[]
    for f,a in zip(y,rows,strict=True):
        assert a.shape[1]==6 and len(a)<=300 and np.isfinite(a).all() and (a[:,2:4]>a[:,:2]).all()
        assert (a[:,4]>.001).all() and (a[:,4]<=1.).all() and (np.diff(a[:,4])<=0).all()
        frames.append(dict(f,boxes=a[:,:4],scores=a[:,4],classes=a[:,5].astype(int),ious=iou(f["truth"],a[:,:4])))
    return dict(frames=sorted(frames,key=lambda f:f["name"]),dataset=ds,names=NAMES[ds],
                iou_thresholds=np.linspace(.50,.95,10,dtype=np.float32).tolist())

def point(r):
    from scripts.metrics import group_metrics,pool
    a,_=group_metrics(r,"all");g,_=group_metrics(r,"slender")
    gt,indices,classes,conf,hits=pool(r,"slender")
    mask=(classes!=len(r["names"])-1)&(conf>=.25)&(hits[:,0]!=-2)
    tp=int((mask & (hits[:,0]>=0)).sum())
    return dict(all=100*a["macro_ap"],slender=100*g["weighted_ap"],residual=100*g["without_dominant"],
                ap75=100*g["weighted_ap75"],recall=100*a["r50"],residual_recall=100*tp/gt[:,:-1].sum(),
                residual_false=int(mask.sum()-tp),dominant=100*g["classes"][r["names"][-1]]["ap"])

def guard():
    if not __debug__ or Path.cwd()!=ROOT or not sys.dont_write_bytecode:
        raise RuntimeError("Use project root, -B and assertions enabled")
