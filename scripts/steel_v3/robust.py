"""Supplementary all-object operating points, group-priority sensitivity and paired errors."""
from scripts.steel_v2 import common as C
from scripts import metrics as M
import sys, numpy as np
from pathlib import Path

DOC=C.ROOT/"reports/steel_v3/困难组核验约定.md"
BASE=("r0","student","unified")
FIVE=(42,43,44,45,46)
SIZES=(3,4,5,6)
IOU=(.50,.75)
BUDGETS=(.10,.25,.50)
def axes(f):
    return np.asarray(f["targets"],float).reshape(-1,5)[:,3:]

def masks(f,k=4):
    wh=axes(f)
    thin=wh.max(1)>=k*wh.min(1)
    horizontal=thin&(wh[:,0]>wh[:,1])
    return thin,horizontal

def sensitivity(r,k,first):
    n=len(r["names"])
    counts=np.zeros(n,np.int64)
    classes=[];scores=[];status=[]
    for f in r["frames"]:
        cls=np.asarray(f["targets"]).reshape(-1,5)[:,0].astype(int)
        mask=masks(f,k)[0]
        counts+=np.bincount(cls[mask],minlength=n)
        h=M.match(f,np.ones_like(mask) if first else mask,r["iou_thresholds"])
        if first:
            used=h>=0
            h[used]=np.where(mask[h[used]],h[used],-2)
        classes.extend(f["classes"]);scores.extend(f["scores"]);status.append(h)
    order=np.argsort(-np.asarray(scores,np.float32))
    cls=np.asarray(classes,int)[order];hits=np.concatenate(status)[order]
    ap=np.zeros(n)
    for c in np.flatnonzero(counts):
        ap[c]=100*np.mean([M.integrate(a[a!=-2]>=0,counts[c]) for a in hits[cls==c].T])
    keep=np.asarray(r["names"])!=M.DOMINANT[r["dataset"]]
    def weighted(sel):
        t=counts*sel
        return dict(n=int(t.sum()),ap=float(t@ap/t.sum()) if t.sum()>0 else None)
    result=dict(group=weighted(np.ones(n)),residual=weighted(keep))
    if k==4 and not first:
        base=M.group_metrics(r,"slender")[0]
        for arm,name in (("group","weighted_ap"),("residual","without_dominant")):
            assert abs(result[arm]["ap"]-100*base[name])<1e-8
    return result

def bins(f,ds):
    thin,hor=masks(f)
    cls=np.asarray(f["targets"]).reshape(-1,5)[:,0].astype(int)
    residual=thin&(cls!=len(C.NAMES[ds])-1)
    return dict(all=np.ones_like(thin),slender=thin,other=~thin,residual=residual,
                dominant=thin&~residual,horizontal=hor,vertical=thin&~hor)

def operating(r,th):
    # Every method faces the same *global* false-positive budget, including off-group errors.
    scores=[];rows=[];totals={};shapes=[]
    for f in r["frames"]:
        ann=bins(f,r["dataset"])
        hit=M.match(f,ann["all"],[th])[:,0]
        for key,v in ann.items():totals[key]=totals.get(key,0)+int(v.sum())
        pos=hit>=0
        row=np.zeros((len(hit),len(ann)+1),int)
        row[pos,:-1]=np.stack(list(ann.values()),1)[hit[pos]]
        row[:,-1]=~pos
        b=np.asarray(f["boxes"]).reshape(-1,4)
        wh=b[:,2:]-b[:,:2]
        shapes.extend(wh.max(1)>=4*wh.min(1))
        scores.extend(f["scores"]);rows.append(row)
    scores=np.array(scores,np.float32)
    order=np.argsort(-scores,kind="stable")
    s=scores[order]
    p=np.concatenate(rows)[order]
    assert np.all(p[:,0]+p[:,-1]==1)
    assert np.all(p[:,1]+p[:,2]==p[:,0])
    thin=np.array(shapes)[order]
    ends=np.flatnonzero(np.r_[s[1:]!=s[:-1],True])+1 if len(s) else np.array([],int)
    values=np.vstack((np.zeros((1,p.shape[1]),int),p.cumsum(0)))
    def at(i):
        z=values[i];fps=z[-1]
        summary={}
        for j,name in enumerate(totals):
            gt=totals[name];tp=int(z[j])
            assert 0<=tp<=gt
            summary[name]=dict(n=gt,tp=tp,recall=100*tp/gt if gt else None)
        return dict(included=int(i),fp=int(fps),fp_per_image=float(fps/len(r["frames"])),
                    fp_thin=int(thin[:i]@p[:i,-1]),fp_other=int((~thin[:i])@p[:i,-1]),groups=summary)
    return dict(fixed=at(int((s>=.25).sum())),stored=at(len(s)),
        **{f"fp_{b:g}":at(ends[values[ends,-1]<=b*len(r["frames"])].max(initial=0)) for b in BUDGETS})

def cases(r):
    ds=r["dataset"];main=len(r["names"])-1
    unseen=set(C.load(C.ROOT/"reports/support.json")["gc10"]["val_unseen_sources"]) if ds=="gc10" else None
    result={}
    for f in r["frames"]:
        mask=bins(f,ds)
        hit=M.match(f,mask["all"],[.3,*IOU])
        scores=np.asarray(f["scores"],float)
        for i in np.flatnonzero(mask["slender"]):
            cls=int(f["targets"][i][0]);ids=np.asarray(f["classes"])==cls
            same=np.asarray(f["ious"][i])*ids
            pick=scores>=.25
            key=f["name"]+"#"+str(i)
            xy=np.asarray(f["truth"][i])
            shape=axes(f)[i]
            wh=xy[2:]-xy[:2]
            ai=[int(shape.argmin()),int(shape.argmax())]
            assert ai[0]!=ai[1] and key not in result
            geo=None
            sel=np.flatnonzero((hit[:,0]==i)&pick)
            if len(sel):
                assert len(sel)==1
                j=sel[0];delta=(np.asarray(f["boxes"][j])-xy).reshape(2,2)
                err=np.abs(delta.mean(0))/wh
                size=np.abs(delta[1]-delta[0])/wh
                geo=dict(short_center=float(err[ai[0]]),short_span=float(size[ai[0]]),
                    long_center=float(err[ai[1]]),long_span=float(size[ai[1]]),iou=float(same[j]))
            def index(col):
                ids=np.flatnonzero((hit[:,col]==i)&pick)
                return int(ids[0]) if len(ids) else None
            z=dict(image=f["name"],source=f["source"],idx=int(i),class_name=r["names"][cls],
                dominant=cls==main,unseen=None if unseen is None else f["name"] in unseen,
                original_size=shape.tolist(),truth=xy.tolist(),chosen_50=index(1),chosen_75=index(2),
                hit_50=index(1) is not None,hit_75=index(2) is not None,
                highest_same_class_iou=float(same[pick].max(initial=0)),
                max_stored_iou=float(same.max(initial=0)),geometry=geo)
            result[key]=z
    assert len(result)=={"neu":64,"gc10":66}[ds]
    return result

def selection(v,part):
    if part=="all_slender":return True
    if part=="residual":return not v["dominant"]
    if part=="unseen_residual":return v["unseen"] and not v["dominant"]
    if part=="dominant":return v["dominant"]
    if part=="unseen":return v["unseen"]
    raise KeyError(part)

def compare(a,b):
    assert a.keys()==b.keys()
    parts=("all_slender","residual","dominant","unseen","unseen_residual")
    results={}
    for part in parts:
        ids=[k for k in a if selection(a[k],part)]
        if not ids:continue
        both=[k for k in ids if a[k]["geometry"] and b[k]["geometry"]]
        summary=dict(n=len(ids),images=len({a[k]["image"] for k in ids}),sources=len({a[k]["source"] for k in ids}),
                     common=len(both))
        for x,name in ((a,"candidate"),(b,"reference")):
            summary[name]=dict(
               hit_50=sum(x[k]["hit_50"] for k in ids),hit_75=sum(x[k]["hit_75"] for k in ids),
               permissive_stored_50=sum(x[k]["max_stored_iou"]>=.5 for k in ids),
               permissive_stored_75=sum(x[k]["max_stored_iou"]>=.75 for k in ids),
               matched_30=sum(x[k]["geometry"] is not None for k in ids),
               mean_geometry={key:float(np.mean([x[k]["geometry"][key] for k in both])) for key in x[both[0]]["geometry"]} if both else None)
        for name in ("hit_50","hit_75"):
            summary[name]=dict(gained=[k for k in ids if a[k][name] and not b[k][name]],
                               lost=[k for k in ids if b[k][name] and not a[k][name]])
        results[part]=summary
    return results

def single(r):
    sam=M.group_metrics(r,"all")[0]["classes"]
    keep=[v["ap"] for c,v in sam.items() if c!=M.DOMINANT[r["dataset"]] and v["ap"] is not None]
    return dict(no_major_macro=100*float(np.mean(keep)),operating={str(v):operating(r,v) for v in IOU},
        sensitivity={("global" if a else "priority")+str(k):sensitivity(r,k,a) for a in (False,True) for k in SIZES},
        cases=cases(r))

def read(ds,study,arms,focus="full"):
    from scripts.steel_v3 import reporting as R
    assert ds in C.NAMES
    if study=="benchmark":
        assert focus=="unified" and not arms
        d=C.ROOT/"reports/steel_v3/benchmark"/ds
        deps=[C.ROOT/"reports/steel_unified"/ds/"best.json"]
    else:
        d=C.ROOT/"reports/steel_v3"/study/ds
        assert (d/"formal.json").is_file()
        deps=[d/"best.json",d/"formal.json"]
        C.check(C.load(deps[0])["files"])
    src=C.R/"steel_v3"/study
    files=[DOC,Path(__file__),Path(M.__file__),*deps]
    cases_by_arm={}; result={}
    for arm in (*BASE,*arms):
        values={}
        for s in (FIVE if ds=="neu" and arm=="r0" else C.SEEDS):
            p=R.ref(ds,"best",arm,s) if arm in BASE else R.target(src,ds,"best",s,arm)
            files.append(p)
            r=C.readgz(p)
            assert r["seed"]==s and r["dataset"]==ds
            values[s]=single(r)
        cases_by_arm[arm]={s:v.pop("cases") for s,v in values.items()}
        result[arm]=values
    comparisons={a:{s:compare(cases_by_arm[focus][s],v[s]) for s in C.SEEDS} for a,v in cases_by_arm.items() if a!=focus}
    file=src/ds/"per_object.json"
    C.save(file,cases_by_arm);files.append(file)
    doc=dict(dataset=ds,study=study,development_only=True,focus=focus,arms=result,compared=comparisons,files=C.hashes(files))
    C.save(d/"supplement.json",doc)
    print(study,ds,focus,len(cases_by_arm),C.sha(d/"supplement.json"),flush=True)

if __name__=="__main__":
    C.guard()
    a,ds=sys.argv[1:]
    if a=="benchmark":read(ds,a,(),"unified")
    elif a=="parity":
        from models.steel_v3.parity import ARMS
        read(ds,a,ARMS)
    else:raise ValueError(a)
