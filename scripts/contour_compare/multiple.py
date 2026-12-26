"""Descriptive single/multiple-target analysis specified in 敏感性检查.md, with fixed saved results."""
from scripts.contour_compare import effects as E
from scripts.contour_compare.effects import (ROOT,OUT,sys,Path,np,put,digest,read_json,joint,
                                             SEEDS,group_metrics,pool,identity)
from scripts.metrics import groups,DOMINANT

SETS=("all_frames","single","multiple","multiple_same_class","multiple_classes","multiple_slender","empty")
ARMS=("base","off","main","r0_main")


def select(f):
    a=np.asarray(f["targets"]).reshape(-1,5)
    out=["all_frames"]
    if len(a)==0:out.append("empty")
    elif len(a)==1:out.append("single")
    else:
        out+=["multiple","multiple_classes" if len(set(a[:,0]))>1 else "multiple_same_class"]
        if groups(f)["slender"].sum()>=2: out.append("multiple_slender")
    return out


def tally(r,frames):
    result=dict(images=len(frames),sources=len({f["source"] for f in frames}))
    for k in ("all","slender"):
        g,_=group_metrics(r,k,frames)
        counts,_,cls,score,hits=pool(r,k,frames)
        v=dict(gt=g["n"],ap=None if not g["n"] else 100*g["macro_ap" if k=="all" else "weighted_ap"])
        if k=="slender": v["without_dominant"]=None if g.get("without_dominant") is None else 100*g["without_dominant"]
        for idx in (0,5):
            keep=(score>=.25)&(hits[:,idx]!=-2)
            ok=keep&(hits[:,idx]>=0)
            tp=int(ok.sum());fp=int(keep.sum())-tp
            if idx==0 and g["n"]: assert tp==g["tp_at_025"]
            assert counts.sum()==g["n"] and tp<=g["n"] and fp>=0
            v[str(50+5*idx)]=dict(tp=tp,fp=fp,fn=g["n"]-tp,fp_per_frame=fp/len(frames),
                         recall=100*tp/g["n"] if g["n"] else None,
                         precision=100*tp/(tp+fp) if tp+fp else None)
        result[k]=v
    return result


def parts(r):
    all_frames={item:[] for item in SETS}
    for f in r["frames"]:
        for k in select(f): all_frames[k].append(f)
    result={name:tally(r,v) for name,v in all_frames.items() if v}
    for name,pieces in (("all_frames",("single","multiple","empty")),("multiple",("multiple_same_class","multiple_classes"))):
        kids=[result[p] for p in pieces if p in result]
        assert sum(x["images"] for x in kids)==result[name]["images"]
        for k in ("all","slender"):
            assert sum(x[k]["gt"] for x in kids)==result[name][k]["gt"]
            for j in ("50","75"):
                for q in ("tp","fp","fn"):
                    assert sum(x[k][j][q] for x in kids)==result[name][k][j][q]
    return result


def average(rows):
    first=rows[0]
    if isinstance(first,dict):
        assert all(x.keys()==first.keys() for x in rows)
        return {k:average([x[k] for x in rows]) for k in first}
    if any(z is None for z in rows): return None
    return float(np.mean(rows))


def run(ds,role):
    f=OUT/ds/f"effects_{role}.json"
    check=read_json(f)
    records={};mean={};signature={}
    for q in (f,Path(__file__),E.PLAN,Path(E.__file__),ROOT/"scripts/metrics.py"):
        signature[q.relative_to(ROOT).as_posix()]=digest(q)
    orig=None
    for arm in ARMS:
        records[arm]={}
        for i,s in enumerate(joint.FIVE if arm=="base" and ds=="neu" else SEEDS):
            r,p=E.records(ds,arm,s,role)
            signature[p.relative_to(ROOT).as_posix()]=digest(p)
            if orig is None:orig=identity(r)
            assert identity(r)==orig
            z=parts(r)
            for k in ("all","slender"):
                for j in ("50","75"):
                    a=z["all_frames"][k][j]
                    b=check["metrics"][arm]["point"][i][k][j]
                    assert all(abs(x-b[t])<1e-9 for t,x in a.items())
            records[arm][str(s)]=z
        mean[arm]=average(list(records[arm].values()))
    for q in mean["main"]:
        v=mean["main"][q];b=mean["base"][q]
        print(ds,role,q,int(v["images"]),int(v["slender"]["gt"]),
              None if not v["slender"]["gt"] else round(v["slender"]["ap"]-b["slender"]["ap"],3))
    put(OUT/ds/f"multiple_{role}.json",dict(dataset=ds,role=role,files=signature,records=records,mean=mean,
                     descriptive_only=True,display_threshold=.25))


if __name__=="__main__":
    assert __debug__ and Path.cwd()==ROOT and sys.dont_write_bytecode
    for ds in sys.argv[1:] or ("neu","gc10"):
        assert ds in ("neu","gc10")
        for role in joint.ROLES: run(ds,role)
