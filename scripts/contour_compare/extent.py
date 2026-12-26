"""Separate nearly full-field annotations from shorter targets without reselecting a detector."""
from scripts.contour_compare import effects as E
from scripts.contour_compare.effects import ROOT,RUNS,OUT,np,sys,Path,joint,read_json,digest,put,N_BOOT,DOMINANT
from scripts.metrics import groups, match, group_metrics, integrate
import datetime

DOC=OUT/"跨画幅诊断预设.md"
DIR=OUT/"extent"
LOCK=DIR/"lock.json"
DATA=("neu","gc10")
TAGS=("all_slender","full_field","partial")
LIMIT=.95


def sources():
    files=[DOC,Path(__file__),Path(E.__file__),Path(joint.__file__),OUT/"画幅对照预设.md",
           ROOT/"scripts/metrics.py",ROOT/"scripts/bootstrap.py",OUT/"operating/lock.json",
           OUT/"rules/lock.json",OUT/"敏感性检查.md",OUT/"工作阈值预设.md",
           *[ROOT/("scripts/"+p+".py") for p in ("contour_nested/score","contour_nested/layout",
                                              "contour_nested/study","contour_compare/operating")]]
    return {x.relative_to(ROOT).as_posix():digest(x) for x in files}


def select(frame,part):
    assert part in TAGS
    keep=groups(frame)["slender"]
    if part=="all_slender": return keep
    wh=np.asarray(frame["targets"]).reshape(-1,5)[:,3:]
    w,h=wh.T
    height,width=frame["size"]
    f=np.where(w>h,w/width,h/height)>=LIMIT
    return keep&(f if part=="full_field" else ~f)


def curve(r,part,weights,sources):
    from scripts.contour_nested.score import one_curve
    nc=len(r["names"])
    main_id=r["names"].index(DOMINANT[r["dataset"]])
    assert len(r["frames"])==weights.shape[1]==len(sources)
    status=[];conf=[];images=[];cls=[]
    n=np.zeros((len(r["frames"]),nc),np.int32)
    for i,f in enumerate(r["frames"]):
        selected=select(f,part)
        labels=np.asarray(f["targets"]).reshape(-1,5)[:,0].astype(int)
        n[i]=np.bincount(labels[selected],minlength=nc)
        status.append(match(f,selected,r["iou_thresholds"]))
        conf.extend(f["scores"])
        cls.extend(f["classes"])
        images.extend([i]*len(f["scores"]))
    order=np.argsort(-np.asarray(conf,dtype=np.float32))
    ids=np.asarray(images)[order];classes=np.asarray(cls)[order]
    hits=np.concatenate(status)[order]
    total=weights.astype(np.float64)@n
    ap=np.zeros_like(total)
    for i in range(nc):
        if total[0,i]==0: continue
        take=classes==i
        for a in hits[take].T:
            valid=a!=-2
            success=a[valid]>=0
            y=one_curve(success,ids[take][valid],total[:,i],weights)
            assert abs(y[0]-integrate(success,total[0,i]))<1e-10
            ap[:,i]+=y/10
    vals={};sizes={}
    for exclude in (False,True):
        q=part+("_without_dominant" if exclude else "")
        m=n.copy()
        if exclude: m[:,main_id]=0
        w=weights.astype(np.float64)@m
        den=w.sum(1)
        vals[q]=100*np.divide((ap*w).sum(1),den,out=np.full(len(den),np.nan),where=den>0)
        sizes[q]=dict(boxes=int(den[0]),positive_sources=len(set(sources[i] for i in np.flatnonzero(m.sum(1)>0))),
                      by_class=dict(zip(r["names"],m.sum(0).tolist(),strict=True)))
    if part=="all_slender":
        official=group_metrics(r,"slender")[0]
        assert abs(vals[part][0]-100*official["weighted_ap"])<1e-8
        assert abs(vals[part+"_without_dominant"][0]-100*official["without_dominant"])<1e-8
    return vals,sizes


def metrics(r,draw,ids):
    vals={};counts={}
    for name in TAGS:
        p,c=curve(r,name,draw,ids)
        vals.update(p);counts.update(c)
    for suffix in ("","_without_dominant"):
        assert counts["all_slender"+suffix]["boxes"]==sum(counts[k+suffix]["boxes"] for k in TAGS[1:])
    return vals,counts


def compare(data,meta,independent):
    output={}
    for key,n in meta.items():
        def average(tag,stream):
            a=np.stack([v[key] for v in data[tag]])
            if independent:
                picks=joint.seed_draws(len(a),stream)
                rep=a[picks,np.arange(1,N_BOOT+1)[:,None]].mean(1)
            else:
                assert len(a)==1
                rep=a[0,1:]
            return a[:,0].mean(),rep
        summary={}
        if n["boxes"]:
            v,x=average("main",1)
            for tag in ("base","off"):
                b,y=average(tag,0)
                delta=x-y
                count=int(np.isfinite(delta).sum())
                interval=(np.quantile(delta[np.isfinite(delta)],[.025,.975],method="linear").tolist()
                          if n["positive_sources"]>=5 and count>=.99*N_BOOT else None)
                summary["main_minus_"+tag]=dict(main=v,reference=b,delta=v-b,interval=interval,draws=count)
        output[key]=dict(**n,comparisons=summary)
    return output


def run(ds,role):
    assert read_json(LOCK)["files"]==sources()
    assert ds in DATA and role in ("best","last","nested")
    data={};files=[];reference=None;meta=None
    nested=role=="nested"
    if nested:
        from scripts.contour_compare import operating as O
        from scripts.contour_nested import score,layout as L
        p=L.OUT/ds/"results.json";files.append(p)
        report=read_json(p)
        names,draw,_=score.samples(ds)
        table=L.table(ds)
        ids=[table[k]["cluster" if ds=="neu" else "coil"] for k in names]
    else:
        p=OUT/ds/f"effects_{role}.json"
        report=read_json(p)
        files.append(p)
    for tag in ("base","off","main"):
        data[tag]=[]
        arm="teacher" if tag=="base" else tag
        for s in ([None] if nested else (joint.FIVE if ds=="neu" and tag=="base" else E.SEEDS)):
            if nested:
                r=O.source(ds,arm,report)
                files.append(O.nested.DEST/ds/f"{arm}_outer.npz")
                assert [f["name"] for f in r["frames"]]==names
            else:
                r,path=E.records(ds,tag,s,role)
                files.append(path)
            if reference is None:
                reference=E.identity(r)
                if not nested:
                    draw=E.bootstrap_counts(r)
                    ids=[f["source"] for f in r["frames"]]
            else: assert E.identity(r)==reference
            a,m=metrics(r,draw,ids)
            if meta is None: meta=m
            assert meta==m
            data[tag].append(a)
            print(ds,role,tag,s,round(a["all_slender"][0],4),flush=True)
    result=compare(data,meta,not nested)
    for a,b in (("all_slender","slender"),("all_slender_without_dominant","slender_without_dominant")):
        for k,z in result[a]["comparisons"].items():
            if nested:
                chk=report["comparisons"][k.replace("base","teacher")][b]
                vals=[chk["delta"],*chk["source95"]]
            else:
                chk=report["contrasts"][k][b]
                vals=[chk["value"],*chk["joint95"]]
            np.testing.assert_allclose([z["delta"],*z["interval"]],vals,rtol=0,atol=1e-8)
    put(DIR/f"{ds}_{role}.json",dict(files={f.relative_to(ROOT).as_posix():digest(f) for f in files},
        lock=digest(LOCK),dataset=ds,role=role,independent_seeds=not nested,results=result))
    print(ds,role,[(k,z["boxes"],z["positive_sources"],round(z["comparisons"]["main_minus_base"]["delta"],3)
           if z["boxes"] else None) for k,z in result.items()],flush=True)


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    if sys.argv[1:]==["lock"]:
        assert not DIR.exists() and not (ROOT/"reports/contour_gc/main/decision.json").exists()
        put(LOCK,dict(created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           files=sources(),limit=LIMIT,readouts=["best","last","nested"],reps=N_BOOT))
        print(digest(LOCK))
    else:
        assert sys.argv[1] in ("validation","nested","verify")
        for ds in DATA:
            for role in (("best","last","nested") if sys.argv[1]=="verify" else
                         ("best","last") if sys.argv[1]=="validation" else ("nested",)):
                if sys.argv[1]=="verify": assert (DIR/f"{ds}_{role}.json").exists()
                run(ds,role)
