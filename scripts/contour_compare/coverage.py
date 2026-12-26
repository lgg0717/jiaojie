"""Diagnostic only: use ground truth on held training images to characterize proposal limitations."""
from scripts.contour_compare import effects as E
from scripts.contour_compare.effects import ROOT,RUNS,np,Path,sys,read_json,digest
from scripts.metrics import match,DOMINANT
from collections import Counter
import yaml

DOC=E.OUT/"训练候选覆盖检查.md"
META={"neu":("cf_candidates","crossfit/neu_folds.json",(200,200),(16,16,656,656),559),
      "gc10":("contour_gc_candidates","contour_gc/folds.json",(2048,1000),(16,19,656,332),561)}
THR=np.array([.5,.75,.9],np.float32)


def ious(truth,rows):
    if not len(rows): return np.zeros((len(truth),0),np.float32)
    a,b=truth[:,None],rows[None,:,:4]
    inter=np.prod(np.maximum(np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2]),0),axis=-1)
    area=np.prod(a[...,2:]-a[...,:2],axis=-1)+np.prod(b[...,2:]-b[...,:2],axis=-1)
    return inter/(area-inter+1e-7)


def corrected(gt,rows,win):
    b=rows[:24,:4].copy()
    if len(b):
        limits=np.maximum(b[:,2:]-b[:,:2],1e-3)*.15
        limits*=rows[:24,4:5]>=.01
        d=np.tile(limits,(1,2))
        q=np.clip(gt,b-d,b+d)
        z=np.column_stack((np.maximum(q[:,:2],win[:2]),np.minimum(q[:,2:],win[2:])))
        b=np.where((z[:,2:]-z[:,:2]>1.).all(1)[:,None],z,q)
    return np.concatenate((b,rows[24:,:4]))


def scan(ds,n,post,pre,scores):
    _,_,size,window,_=META[ds]
    f=ROOT/f"data/{ds}/labels/train"/(Path(n).stem+".txt")
    assert f.resolve()==f and Path(n).name==n
    labels=np.fromstring(f.read_text("utf-8-sig"),sep=" ").reshape(-1,5)
    _,idx=np.unique(labels,axis=0,return_index=True)
    labels=labels[np.sort(idx)]
    original=labels[:,3:]*size
    slender=original.max(1)>=4*original.min(1)
    if not slender.any(): return []
    win=np.asarray(window,np.float32)
    xy=labels[:,1:3]*(win[2:]-win[:2])+win[:2]
    wh=labels[:,3:]*(win[2:]-win[:2])
    gt=np.column_stack((xy-wh*.5,xy+wh*.5)).astype(np.float32)
    post_iou=ious(gt,post)
    top_iou=ious(gt,pre)
    frame=dict(ious=post_iou,targets=labels,classes=post[:,5],scores=post[:,4])
    assignment=match(frame,slender,THR)
    result=[]
    for j in np.where(slender)[0]:
        cls=int(labels[j,0])
        same=post[:,5]==cls
        axis=original[j].argmax()
        ideal=ious(gt[j:j+1],corrected(gt[j],post,win))[0]
        record=dict(name=n,index=int(j),category=cls,horizontal=bool(axis==0),span=float(labels[j,3+axis]),
            post_same=float(post_iou[j,same].max(initial=0)),post_all=float(post_iou[j].max(initial=0)),
            raw_same=float(top_iou[j,scores[:,cls]>.001].max(initial=0)),raw_all=float(top_iou[j].max(initial=0)),
            oracle=float(ideal[same].max(initial=0)))
        for tag,cut in (("all",.001),("point",.25)):
            record[tag]=(assignment[post[:,4]>=cut]==j).any(0).tolist()
        result.append(record)
    return result


def aggregate(rows):
    if not rows: return dict(n=0)
    hits={str(round(float(t),2)):{k:sum(int(a[k]>=t) for a in rows)
          for k in ("post_same","post_all","raw_same","raw_all","oracle")} for t in THR}
    for j,d in enumerate(hits.values()):
        for k in ("all","point"): d[k]=sum(int(a[k][j]) for a in rows)
        assert d["post_all"]>=d["post_same"]>=d["all"]>=d["point"]
        assert d["raw_all"]>=d["raw_same"]
    return dict(n=len(rows),horizontal=sum(a["horizontal"] for a in rows),
         span95=sum(a["span"]>=.95 for a in rows),counts=hits)


def run(ds):
    sub,report,_,_,expected=META[ds]
    store=RUNS/sub
    f=ROOT/"reports"/report
    table=read_json(f)["images"]
    cfg=ROOT/f"configs/{ds}.yaml"
    names=yaml.safe_load(cfg.read_text("utf-8-sig"))["names"]
    names=[names[j] for j in range(len(names))]
    keep=names.index(DOMINANT[ds])
    paths=[DOC,f,cfg,Path(__file__),ROOT/"scripts/metrics.py"]
    rows=[]
    for k in range(3):
        meta=store/f"fold{k}.json"
        a=read_json(meta)
        p=store/f"fold{k}_original.npz"
        paths.extend([meta,p])
        assert digest(p)==a["outputs"]["original"] and a["held"]==sorted(n for n,q in table.items() if q["fold"]==k)
        with np.load(p,allow_pickle=False) as h:
            count=h["count"];post=h["native"];raw=h["boxes"][:,:128];scores=h["scores"][:,:128]
            assert np.all(h["window"]==META[ds][3])
        for n,m,det,box,conf in zip(a["held"],count,post,raw,scores,strict=True):
            rows.extend(scan(ds,n,det[:m],box,conf))
    assert len(rows)==expected
    summary=dict(slender=aggregate(rows),dominant=aggregate([a for a in rows if a["category"]==keep]),
        other_classes=aggregate([a for a in rows if a["category"]!=keep]),
        classes={name:aggregate([a for a in rows if a["category"]==j]) for j,name in enumerate(names)})
    E.put(E.OUT/(ds+"_coverage.json"),dict(dataset=ds,training_only=True,summary=summary,instances=rows,
        files={f.relative_to(ROOT).as_posix():digest(f) for f in paths}))
    print(ds,summary["dominant"],summary["other_classes"],flush=True)


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    for ds in sys.argv[1:] or META: run(ds)
