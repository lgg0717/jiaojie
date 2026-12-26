"""Training-only coil isolation, byte checked resized pixels and private Mosaic pools."""
from scripts.contour_gc.protocol import (ROOT,RUNS,BASE,DATA,OUT,REF,SEEDS,SIZE,HW,split,source_id,put,
                                         read_json,digest,signed,yaml,np,Path,sys,hashlib)
from collections import defaultdict
import cv2
import shutil
from scripts.train import torch,ultralytics
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import colorstr

INDEX=RUNS/"cache/gc10_train_640.json"
CACHE=RUNS/"contour_gc_cache"
PIXELS=CACHE/"train.gray"
FOLDS=OUT/"folds.json"
TRAIN=BASE/"images/train"


def read_boxes(name):
    f=BASE/"labels/train"/(Path(name).stem+".txt")
    a=np.fromstring(f.read_text("utf-8-sig"),sep=" ").reshape(-1,5)
    assert len(np.unique(a,axis=0))==len(a) and (a[:,3:]>0).all()
    return a


def checked_index():
    m=read_json(INDEX)
    assert m["images"]==1840 and m["opencv"]==cv2.__version__ and m["hw"]==list(HW) and m["hw0"]==list(SIZE)
    assert digest(PIXELS)==m["sha256"] and PIXELS.stat().st_size==1840*313*640
    return m


def training_pixels():
    checked_index()
    return np.memmap(PIXELS,dtype=np.uint8,shape=(1840,*HW),mode="r")


def plan():
    cv2.setNumThreads(1)
    ref=read_json(REF)
    fs,key=split("train")
    assert key==ref["splits"]["train"]
    meta=read_json(INDEX)
    CACHE.mkdir(parents=True,exist_ok=True)
    # Keep the migrated index and sources read-only. Cache contains train only.
    rec={}; vectors=[]
    stream=PIXELS.open("xb") if not PIXELS.exists() else None
    try:
        for i,(p,item) in enumerate(zip(fs,meta["files"],strict=True)):
            assert p.name==item["name"] and item["raw"]==digest(p) and item["offset"]==i*313*640
            x=cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR)
            assert x.shape==(*SIZE,3)
            y=cv2.resize(x,HW[::-1],interpolation=cv2.INTER_LINEAR)
            z=np.ascontiguousarray(y[:,:,0])
            assert np.array_equal(y,cv2.cvtColor(z,cv2.COLOR_GRAY2BGR))
            assert hashlib.sha256(y).hexdigest()==item["resized_bgr"]
            if stream: stream.write(z.tobytes())
            box=read_boxes(p.name)
            wh=box[:,3:]*SIZE[::-1]; thin=(wh.max(1)>=4*wh.min(1))
            cls=box[:,0].astype(int)
            v=np.r_[1,np.bincount(cls,minlength=10),thin.sum(),(thin&(cls!=9)).sum(),not len(cls)]
            vectors.append(v)
            rec[p.name]=dict(index=i,coil=source_id("gc10",p.name),pixels=hashlib.sha256(x).hexdigest(),
                             resized=item["resized_bgr"])
    finally:
        if stream: stream.close()
    checked_index()
    vectors=np.asarray(vectors)
    totals=vectors.sum(0)
    assert totals[1:11].sum()==2848 and totals[11]==561 and totals[13]==7
    parent=list(range(len(fs)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    unique={}
    for field in ("coil","pixels","resized"):
        first={}
        for i,entry in enumerate(rec.values()):
            a,b=sorted((root(i),root(first.setdefault(entry[field],i))))
            parent[b]=a
        unique[field]=len(first)
    assert unique["coil"]==433
    clusters=defaultdict(list)
    for i in range(len(fs)): clusters[root(i)].append(i)
    items=list(clusters)
    rng=np.random.default_rng(20261223)
    rng.shuffle(items)
    counts={k:vectors[clusters[k]].sum(0) for k in items}
    # Fixed greedy allocation of groups ordered by relative contribution to the rarest stratum.
    weights=np.array([20,*([1]*10),4,3,.1])
    score=lambda a:((a/np.maximum(totals,1))**2*weights).sum()
    loads=np.zeros((3,len(weights)),dtype=np.int64)
    for j in sorted(items,key=lambda k:-score(counts[k])):
        f=int(min(rng.permutation(3),key=lambda i:score(loads[i]+counts[j])-score(loads[i])))
        loads[f]+=counts[j]
        for i in clusters[j]: rec[fs[i].name].update(fold=f,cluster=j)
    summary=[]
    for k,z in enumerate(loads):
        summary.append(dict(fold=k,held=int(z[0]),fit=1840-int(z[0]),boxes=z[1:11].tolist(),thin=int(z[11]),
            thin_without_weld=int(z[12]),empty=int(z[13]),coils=len({r["coil"] for r in rec.values() if r["fold"]==k})))
        assert 575<=z[0]<=655 and min(z[1:11])>0
    print(unique,summary,flush=True)
    put(FOLDS,dict(data=key,index=digest(INDEX),resized=digest(PIXELS),unique=unique,images=rec,summary=summary,
                   clusters=len(items),code=digest(Path(__file__)),reference=digest(REF)))


def table(full=False):
    r=read_json(FOLDS)
    assert r["code"]==digest(Path(__file__)) and r["index"]==digest(INDEX) and r["reference"]==digest(REF)
    if full:
        fs,key=split("train")
        assert key==r["data"] and [p.name for p in fs]==list(r["images"])
        assert checked_index()["sha256"]==r["resized"]
    for field in ("coil","pixels","resized","cluster"):
        seen={}
        for i,(name,m) in enumerate(r["images"].items()):
            assert m["fold"]==seen.setdefault(m[field],m["fold"]) and m["index"]==i
            assert m["coil"]==source_id("gc10",name)
    return r["images"]


def membership(k):
    assert k in (0,1,2,None)
    rows=table()
    return {g:[n for n,x in rows.items() if (x["fold"]==k)==hold] for g,hold in (("train",False),("held",True))}


def private(path,k,create,valid=False):
    assert path.resolve().is_relative_to(RUNS) and valid==(k is None)
    members=membership(k)
    dest=path/"subset"
    if create: put(path/"membership.json",members)
    assert read_json(path/"membership.json")==members
    for part in (["train","valid"] if valid else ["train"]):
        names=members["train"] if part=="train" else [p.name for p in split("valid")[0]]
        for sub,ext in (("images",".jpg"),("labels",".txt")):
            folder=dest/sub/part
            if create: folder.mkdir(parents=True,exist_ok=False)
            files=[Path(n).stem+ext for n in names]
            for n in files:
                p=BASE/sub/part/n
                q=folder/n
                if create: shutil.copyfile(p,q)
                assert q.resolve()==q and digest(p)==digest(q)
            assert sorted(p.name for p in folder.iterdir())==files
    config=dict(path=dest.as_posix(),train="images/train",val="images/valid" if valid else "images/train",
                names=yaml.safe_load(DATA.read_text("utf-8-sig"))["names"])
    spec=dest/"subset.yaml"
    if create:
        with spec.open("x",encoding="utf8") as f: yaml.safe_dump(config,f,sort_keys=False)
    assert yaml.safe_load(spec.read_text("utf8"))==config
    gray=dest/"train.gray"
    meta=checked_index()
    t=table()
    if create:
        raw=training_pixels()
        with gray.open("xb") as f:
            for n in members["train"]: f.write(raw[t[n]["index"]].tobytes())
    mapped=np.memmap(gray,mode="r",dtype=np.uint8,shape=(len(members["train"]),*HW))
    assert gray.stat().st_size==mapped.size
    for i,n in enumerate(members["train"]):
        assert hashlib.sha256(cv2.cvtColor(mapped[i],cv2.COLOR_GRAY2BGR)).hexdigest()==t[n]["resized"]
    return spec


class PrivatePixels(YOLODataset):
    bank=None

    def __getstate__(self):
        state=self.__dict__.copy()
        state["bank"]=None
        return state

    def load_image(self,i,rect_mode=True,resize_short=False):
        assert rect_mode and not resize_short and not self.cache and self.augment and self.imgsz==640
        if self.ims[i] is not None: return self.ims[i],self.im_hw0[i],self.im_hw[i]
        if self.bank is None:
            p=Path(self.im_files[0]).parents[2]/"train.gray"
            assert p.stat().st_size==len(self)*313*640
            self.bank=np.memmap(p,dtype=np.uint8,mode="r",shape=(len(self),*HW))
        im=cv2.cvtColor(self.bank[i],cv2.COLOR_GRAY2BGR)
        self.ims[i],self.im_hw0[i],self.im_hw[i]=im,SIZE,HW
        self.buffer.append(i)
        if 1<len(self.buffer)>=self.max_buffer_length:
            j=self.buffer.pop(0)
            self.ims[j],self.im_hw0[j],self.im_hw[j]=None,None,None
        return im,SIZE,HW


class UsePrivate:
    def build_dataset(self,img_path,mode="train",batch=None):
        if mode!="train": return super().build_dataset(img_path,mode,batch)
        a=self.args
        assert Path(img_path).resolve()==self.save_dir/"subset/images/train"
        assert a.imgsz==640 and a.task=="detect" and not a.rect and not a.cache and a.fraction==1
        d=PrivatePixels(img_path=img_path,imgsz=640,batch_size=batch,augment=True,hyp=a,rect=False,cache=None,
             single_cls=a.single_cls or False,stride=32,pad=0.,prefix=colorstr("train: "),task=a.task,
             classes=a.classes,data=self.data,fraction=1.)
        assert d.augment and not d.cache and d.channels==3
        assert [Path(p).name for p in d.im_files]==read_json(self.save_dir/"membership.json")["train"]
        assert not any(Path(p).exists() for p in d.npy_files)
        return d


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    plan()
    print(len(table(True)),digest(FOLDS),flush=True)
