"""Generate an offline audit of every slender validation annotation for the fixed first seed."""
from scripts.contour_compare import effects as e
from scripts.contour_compare.effects import ROOT,RUNS,Path,sys,json,np,digest,read_json,joint
from scripts.metrics import match,groups,DOMINANT,group_metrics
import base64

OUT=ROOT/"reports/contour_delivery"
LAYOUT=Path(__file__).with_suffix(".html")
SPLIT={"neu":"val","gc10":"valid"}
WINDOW={"neu":(16,16,656,656),"gc10":(16,19,656,332)}
IOU=[.5,.75,.9,.95]
TAGS=("base","off","main")


def project(b,ds,height,width):
    x,y,r,t=WINDOW[ds]
    a=(np.asarray(b)-[x,y,x,y])*[width/(r-x),height/(t-y),width/(r-x),height/(t-y)]
    return np.clip(a,0,[width,height,width,height]).tolist()


def build(ds):
    models=[];sources=[Path(__file__),LAYOUT,e.PLAN,ROOT/"scripts/metrics.py",Path(e.__file__)]
    for tag in TAGS:
        r,f=e.records(ds,tag,42,"best")
        models.append(r);sources.append(f)
        assert e.identity(r)==e.identity(models[0])
    photos=[];cases=[];pictures={}
    for frames in zip(*(r["frames"] for r in models),strict=True):
        f=frames[0]
        name=f["name"]
        slender=groups(f)["slender"]
        if not slender.any(): continue
        height,width=f["size"]
        pic=ROOT/"data"/ds/"images"/SPLIT[ds]/name
        assert pic.resolve()==pic and Path(name).name==name and name not in pictures
        pictures[name]=digest(pic)
        photos.append(dict(name=name,width=width,height=height,jpg=base64.b64encode(pic.read_bytes()).decode("ascii")))
        matches=[match(z,slender,IOU) for z in frames]
        for index in np.flatnonzero(slender).tolist():
            label,_,_,w,h=f["targets"][index]
            predictions=[]
            for a,m in zip(frames,matches,strict=True):
                related=[]
                for j,cls in enumerate(a["classes"]):
                    if cls==label:
                        b=project(a["boxes"][j],ds,height,width)
                        related.append([*b,a["scores"][j],a["ious"][index][j],(m[j]==index).tolist()])
                assert all(sum(int(q[6][k]) for q in related)<=1 for k in range(len(IOU)))
                predictions.append(related)
            cases.append(dict(image=len(photos)-1,index=index,cls=r["names"][int(label)],ar=max(w/h,h/w),
                orientation="水平" if w>h else "竖直",truth=project(f["truth"][index],ds,height,width),pred=predictions))
    assert len(cases)==dict(neu=64,gc10=66)[ds]
    data=dict(dataset=ds,split=SPLIT[ds],names=r["names"],dominant=DOMINANT[ds],photo=photos,cases=cases)
    census={}
    for j,threshold in enumerate(IOU):
        hits=np.asarray([[any(b[6][j] and b[4]>=.25 for b in boxes) for boxes in item["pred"]] for item in cases])
        if j==0:
            for r,k in zip(models,hits.sum(0),strict=True):
                assert group_metrics(r,"slender")[0]["tp_at_025"]==k
        by_ref={}
        for i in (0,1):
            x,y=hits[:,i],hits[:,2]
            by_ref[TAGS[i]]=dict(gain=int((~x&y).sum()),lost=int((x&~y).sum()),
                both=int((x&y).sum()),neither=int((~x&~y).sum()))
            assert sum(by_ref[TAGS[i]].values())==len(cases)
        census[str(threshold)]=dict(total=dict(zip(TAGS,hits.sum(0).tolist(),strict=True)),changes=by_ref)
    html=LAYOUT.read_text("utf8")
    assert html.count("__PAYLOAD__")==1
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    html=html.replace("__PAYLOAD__",payload)
    dest=RUNS/"contour_gallery"/ds/"index.html"
    joint.check_out(dest,html.encode("utf8"),"write")
    e.put(OUT/(ds+"_gallery.json"),dict(files={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
        split=SPLIT[ds],seed=42,dataset=ds,pictures=pictures,images=len(photos),targets=len(cases),
        threshold=.25,metrics=census,output=dest.relative_to(ROOT).as_posix(),sha256=digest(dest)))
    print(dest,len(photos),len(cases),dest.stat().st_size,census["0.75"],flush=True)


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    for ds in sys.argv[1:] or SPLIT:
        assert ds in SPLIT
        build(ds)
