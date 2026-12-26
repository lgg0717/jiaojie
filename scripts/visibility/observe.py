"""Measure clipping of original training boxes in native four-image Mosaic and affine crops.

The unit is one appearance of an annotation among four source images. No validation file is opened.
The seed controls this fresh, single-worker dry run. It cannot reproduce past training worker RNG.
"""
import argparse
from copy import deepcopy
import csv
import gzip
import json
import random
from pathlib import Path

from scripts.train import ROOT, RUNS, write_json, digest, timestamp, torch, ultralytics, yaml
import cv2
import numpy as np
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.augment import Mosaic,RandomPerspective
from scripts.gray_cache import create

OUT=RUNS/"visibility"
REPORT=ROOT/"reports/visibility"
W=640
SEEDS=(42,43,44)


def training_data(ds):
    assert ds in ("neu","gc10")
    data=yaml.safe_load((ROOT/"configs"/(ds+".yaml")).read_text("utf-8-sig"))
    data["names"]=dict(enumerate(data["names"])) if isinstance(data["names"],list) else data["names"]
    data["nc"]=len(data["names"])
    folder=ROOT/"data"/ds/"images/train"
    assert folder.resolve()==Path(data["path"])/data["train"] and "test" not in data
    recipe=yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf-8-sig"))
    assert recipe["mosaic"]==1.0 and recipe["degrees"]==recipe["mixup"]==0
    cfg=get_cfg()
    for k,v in recipe.items():
        setattr(cfg,k,v)
    if ds=="gc10":
        dataset=create(cfg,str(folder),16,data)
    else:
        dataset=YOLODataset(img_path=str(folder),imgsz=W,batch_size=16,augment=True,hyp=cfg,rect=False,
                            cache=None,single_cls=False,stride=32,pad=0.0,task=cfg.task,classes=None,
                            data=data,fraction=1.0)
    assert len(dataset)==dict(neu=1296,gc10=1840)[ds] and all(Path(x).parent==folder for x in dataset.im_files)
    return dataset


def source(item):
    part=item["labels_patch"]
    assert part["instances"].normalized
    raw=part["instances"].bboxes.copy().astype(float)
    h,w=part["ori_shape"]
    rh,rw=item["img_shape"]
    # Use full precision for the AR decision, including boxes exactly on the boundary.
    p=Path(part["im_file"])
    assert p.parent.name=="train"
    labelpath=p.parents[2]/"labels/train"/(p.stem+".txt")
    truth=np.fromstring(labelpath.read_text("utf-8-sig"),sep=" ").reshape(-1,5)
    ordinal=np.arange(len(truth))+1
    _,unique=np.unique(truth.astype(np.float32),axis=0,return_index=True)
    if len(unique)<len(truth):
        assert p.stem in {"inclusion_62","patches_198"} and len(unique)==len(truth)-1
        truth,ordinal=truth[unique],ordinal[unique]
    np.testing.assert_allclose(truth,np.hstack((part["cls"],raw)),rtol=0,atol=1.e-6)
    native=truth[:,3:]*[w,h]
    direction=np.argmax(native,axis=1)
    elong=native.max(axis=1)>=4*native.min(axis=1)
    longfrac=truth[np.arange(len(raw)),direction+3]
    shortfrac=truth[np.arange(len(raw)),4-direction]
    center=truth[np.arange(len(raw)),direction+1]
    gap=(np.minimum(center,1-center)-.5*longfrac)*np.array([w,h])[direction]
    return p.name,truth[:,0].astype(int),native,direction,elong,raw[:,2:]*[rw,rh],gap,longfrac,shortfrac,ordinal


def check_one(dataset,index,policy=None,trace=False):
    labels=dataset.get_image_and_label(index)
    three=dataset.transforms.transforms[0].transforms
    mosaic,affine=three[0],three[-1]
    assert isinstance(mosaic,Mosaic) and isinstance(affine,RandomPerspective) and mosaic.n==4 and mosaic.p==1
    assert all(t.p==0 for t in three[1:-1])
    if trace:
        original=deepcopy(labels)
        rng=random.getstate()
        np_rng=np.random.get_state()
        buf=dataset.buffer.copy()
    random.uniform(0,1)
    layout=mosaic.get_params(labels)
    if trace:
        ids=[[p["labels_patch"]["im_file"] for p in layout["layout"]]]
    if policy:
        layout=policy(layout,affine)
    info=[]
    for i,item in enumerate(layout["layout"]):
        name,classes,native,axis,elongated,wh,gap,length,thick,ordinal=source(item)
        offset=len(info)
        for j in range(len(classes)):
            info.append(dict(image=name,ordinal=ordinal[j],slot=i,cls=int(classes[j]),
                             vertical=int(axis[j]),slender=int(elongated[j]),ratio=native[j].max()/native[j].min(),
                             extent=length[j],thickness=thick[j],gap_px=gap[j],w=wh[j,0],h=wh[j,1]))
        item["labels_patch"]["cls"]=np.arange(offset,len(info),dtype=np.float32).reshape(-1,1)
    labels=mosaic.apply_image(labels,layout)
    labels=mosaic.apply_instances(labels,layout)
    labels=mosaic.apply_semantic(labels,layout)
    labels=mosaic.apply_depth(labels,layout)
    labels.pop("mix_labels",None)
    for t in three[1:-1]:
        labels=t(labels)
    params=affine.get_params(labels)
    assert tuple(params["size"])==(640,640) and np.isclose(params["M"][0,0],params["M"][1,1])
    labels=affine.apply_image(labels,params)
    labels=affine.apply_instances(labels,params)
    labels=affine.apply_semantic(labels,params)
    labels=affine.apply_depth(labels,params)
    final={int(k):box for k,box in zip(labels["cls"].ravel(),labels["instances"].bboxes)}
    assert len(final)==len(labels["cls"])
    for j,row in enumerate(info):
        axis=row["vertical"]
        fw,fh=0.,0.
        if j in final:
            x0,y0,x1,y1=map(float,final[j])
            fw,fh=x1-x0,y1-y0
        fl,fs=(fh,fw) if axis else (fw,fh)
        size=np.array([row["w"],row["h"]])*params["scale"]
        l=fl/size[axis]
        s=fs/size[1-axis]
        assert 0<=l<1.0002 and 0<=s<1.0002
        row.update(scale=float(params["scale"]),kept=int(j in final),long_visible=min(1,l),short_visible=min(1,s),
                   ar4_after=int(j in final and max(fl,fs)>=4*min(fl,fs)),
                   original_axis_ar4=int(j in final and fl>=4*fs),long_px=fl,short_px=fs)
    if trace:
        assert not policy
        after=random.getstate(),np.random.get_state()
        random.setstate(rng)
        np.random.set_state(np_rng)
        # Reuse the saved layout source IDs so the FIFO image cache does not change the random sample.
        previous=mosaic.get_indexes
        def same():
            random.choices(list(buf),k=3)
            return [dataset.im_files.index(p) for p in ids[0][1:]]
        mosaic.get_indexes=same
        try:
            observed=dataset.transforms.transforms[0](original)
        finally:
            mosaic.get_indexes=previous
        assert np.array_equal(observed["img"],labels["img"])
        np.testing.assert_allclose(observed["instances"].bboxes,labels["instances"].bboxes,rtol=0,atol=1e-5)
        assert [int(x) for x in observed["cls"].ravel()]==[info[t]["cls"] for t in final]
        assert random.getstate()==after[0]
        np.random.set_state(after[1])
    return info


def measure(datasets,seeds,limit):
    assert ultralytics.__version__=="8.4.192"
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    for ds in datasets:
        for seed in seeds:
            random.seed(seed)
            torch.manual_seed(seed)
            np.random.seed(seed)
            dataset=training_data(ds)
            order=np.random.default_rng(seed).permutation(len(dataset))[:limit]
            dest=OUT/f"{ds}_mosaic_s{seed}{'_smoke' if limit else ''}.csv.gz"
            count=0
            with gzip.open(dest,"wt",encoding="utf-8",newline="") as stream:
                writer=None
                for step,i in enumerate(order):
                    rows=check_one(dataset,int(i),trace=step<16)
                    for row in rows:
                        entry=dict(step=step,**row)
                        if writer is None:
                            writer=csv.DictWriter(stream,fieldnames=list(entry))
                            writer.writeheader()
                        writer.writerow(entry)
                        count+=1
            print(timestamp(),ds,seed,len(order),count,digest(dest),flush=True)


def collect(verify):
    REPORT.mkdir(parents=True,exist_ok=True)
    data=[]
    hashes={}
    for ds in ("neu","gc10"):
        for seed in SEEDS:
            f=OUT/f"{ds}_mosaic_s{seed}.csv.gz"
            hashes[f.name]=digest(f)
            with gzip.open(f,"rt",encoding="utf-8",newline="") as stream:
                data.extend(dict(ds=ds,seed=seed,**r) for r in csv.DictReader(stream))
    def stats(rows):
        valid=[r for r in rows if r["kept"]=="1"]
        longs=[r for r in valid if float(r["long_visible"])>.9999]
        return dict(total=len(rows),retained=len(valid),long_unclipped=len(longs),
                    short_unclipped=sum(float(r["short_visible"])>.9999 for r in valid),
                    long_below_half=sum(float(r["long_visible"])<.5 for r in valid),
                    still_ar4=sum(int(r["original_axis_ar4"]) for r in valid),
                    ar4_any=sum(int(r["ar4_after"]) for r in valid),
                    full_both=sum(float(r["short_visible"])>.9999 for r in longs),
                    long_visible_median=float(np.median([float(r["long_visible"]) for r in valid])) if valid else None,
                    short_visible_median=float(np.median([float(r["short_visible"]) for r in valid])) if valid else None)
    summary={}
    for ds in ("neu","gc10"):
        allrows=[r for r in data if r["ds"]==ds]
        base=[r for r in allrows if r["slot"]=="0" and r["seed"]==42]
        assert len(base)==dict(neu=3018,gc10=2848)[ds]
        assert len({(r["image"],r["ordinal"]) for r in base})==len(base)
        for group,cls in (("slender",None),("other","other"),*(("slender_"+str(c),str(c)) for c in sorted(set(int(t["cls"]) for t in base)))):
            filtered=[r for r in allrows if (r["slender"]=="1" and (cls is None or cls==r["cls"])) or
                      (r["slender"]=="0" and cls=="other")]
            if not filtered:
                continue
            original=[r for r in filtered if r["slot"]=="0" and r["seed"]==42]
            result=dict(gt=len(original),vertical=sum(int(r["vertical"]) for r in original),
                        nearly_complete=sum(float(r["extent"])>.75 for r in original),
                        by_seed={str(seed):stats([r for r in filtered if r["seed"]==seed]) for seed in SEEDS},
                        combined=stats(filtered))
            summary[ds+"_"+group]=result
            if cls in (None,"other","2","5","9"):
                print(ds, group,result["gt"],result["combined"])
    output=dict(version=ultralytics.__version__,seeds=SEEDS,source_files=hashes,code=digest(Path(__file__)),
                actual_image_checks=96,removed_duplicate_rows={"neu":["inclusion_62.txt#7","patches_198.txt#3"],"gc10":[]},groups=summary)
    dest=REPORT/"native_clipping.json"
    json.dumps(output,allow_nan=False)
    if verify:
        assert json.loads(dest.read_text("utf-8"))==json.loads(json.dumps(output,allow_nan=False))
    else:
        write_json(dest,output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["smoke","measure","write","verify"])
    args=p.parse_args()
    if args.mode in ("measure","smoke"):
        smoke=args.mode=="smoke"
        measure(("neu","gc10"),SEEDS[:1] if smoke else SEEDS,20 if smoke else None)
    else:
        collect(args.mode=="verify")
