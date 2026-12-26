"""Cross-fit a fixed calibration recipe with native or compact candidate sources."""
from scripts.contour_nested import study as N
from scripts.contour_nested.study import (C,L,at,A,D,ROOT,RUNS,sys,Path,DATA,NC,np,put,signed,read_json,digest,
                                           timestamp,score,readout,batch_features,tr,groups)
from scripts.contour_rank import study as R
from scripts.metrics import DOMINANT,match
from models.contour import fusion,tabular
from scripts.crossfit import axis_screen
from collections import defaultdict
from scripts.contour_nested.capture import torch

OUT=ROOT/"reports/contour_match"
DOC=OUT/"学生候选迁移预设.md"
LOCK=OUT/"lock.json"
DIR=RUNS/"contour_match"
ORIGINS=("teacher","student")
ARMS=tuple(p+"_"+kind for p in ORIGINS for kind in ("raw",*ORIGINS))


def sources():
    return {**C.inputs(),**R.sources(),**signed([DOC,Path(__file__),C.LOCK,C.train.LOCK,N.LOCK,
        R.LOCK,R.OUT/"decision.json",R.OUT/"neu.json",R.OUT/"gc10.json",Path(axis_screen.__file__),N.CONFIG,
        ROOT/"reports/contour/main/decision.json",ROOT/"reports/contour_gc/main/decision.json"])}


def lock():
    assert not LOCK.exists() and not DIR.exists()
    assert all(not (N.OUT/ds/"results.json").exists() for ds in DATA)
    assert all(not L.run(ds,"student",k).exists() for ds in DATA for k in range(3))
    assert read_json(C.LOCK)["files"]==C.inputs() and read_json(R.LOCK)["files"]==R.sources()
    assert read_json(R.OUT/"decision.json")["status"]=="stop_train_only"
    assert N.SPECS["main"]["weight"]==.75 and A.VIEWS==C.VIEWS
    put(LOCK,dict(files=sources(),created=timestamp(),arms=ARMS,views=C.VIEWS,weight=.75,training_only=True,
                  contrast="student_student minus student_teacher",preregistered_before_outer_students=True))
    print(digest(LOCK),flush=True)


def mirror(ds,k):
    assert ds in DATA and k in range(3)
    return DIR/ds/f"hold{k}/fliplr.npz"


def checked(ds,k):
    q=C.check(ds,"student",k,k)
    p=mirror(ds,k)
    z=read_json(p.with_suffix(".json"))
    assert z["lock"]==digest(LOCK) and z["model"]==q["model"]
    assert z["names"]==q["images"]==C.partition(ds,k) and z["digest"]==digest(p)
    return p


@torch.inference_mode()
def capture(ds,k):
    p=mirror(ds,k)
    if p.with_suffix(".json").exists(): return checked(ds,k)
    info=C.check(ds,"student",k,k)
    names=info["images"]
    src=L.run(ds,"student",k)
    assert not set(names).intersection(read_json(src/"membership.json")["train"])
    net,ckpt=C.load_checkpoint(src/"weights/last.pt",device="cuda:0",fuse=True)
    assert ckpt["training_only"] and ckpt["nesting"]==(ds,"student",k) and ckpt["epoch"]==59
    assert net.model[-1].nc==NC[ds] and net.model[-1].dfl.mode=="span"
    net.float().eval()
    if ds=="gc10":
        raw=C.part.training_pixels()
        table=C.part.table()
    items=defaultdict(list)
    for i in range(0,len(names),8):
        f=names[i:i+8]
        x=C.neu.pixels(f) if ds=="neu" else C.coil.train_image(raw,[table[n]["index"] for n in f])
        x=x.flip(-1)
        output=net(x)
        obs,keep=C.collect(x,output,C.WINDOW[ds])
        C.checks(obs,output[0],keep)
        for key,t in obs.items():items[key].append(t.cpu().numpy())
    a={k:np.concatenate(v) for k,v in items.items()}
    assert all(len(t)==len(names) and np.isfinite(t).all() for t in a.values())
    assert np.all(a["window"]==C.WINDOW[ds]) and a["scores"].shape[-1]==NC[ds]
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open("xb") as f: np.savez_compressed(f,**a)
    put(p.with_suffix(".json"),dict(digest=digest(p),model=info["model"],names=names,
           created=timestamp(),view="fliplr",lock=digest(LOCK)))
    print(ds,k,len(names),flush=True)
    return checked(ds,k)


def samples(ds,k,origin,view):
    assert origin in ORIGINS and view in C.VIEWS
    if view=="original": obs,y=C.load(ds,origin,k,k,view)
    else:
        if origin=="teacher":
            m=read_json((C.neu.STORE if ds=="neu" else A.STORE)/f"fold{k}.json")
            p=C.neu.file_for(k,view) if ds=="neu" else A.destination(k,view)
            assert m["outputs"][view]==digest(p) and m["held"]==C.partition(ds,k)
        else: p=checked(ds,k)
        with np.load(p,allow_pickle=False) as f:obs=dict(f)
        y=(C.samples.annotations if ds=="neu" else C.prior.annotations)(C.partition(ds,k),True)
    assert len(y)==len(obs["count"]) and np.all(obs["window"]==C.WINDOW[ds])
    rows=[a.copy() for a in readout.raw(obs)]
    return batch_features(obs),A.targets(rows,y),rows,y


def two_fold(data):
    keys=sorted(set(k for k,v in data))
    assert len(keys)==2
    x=[];t=[]
    for k in keys:
        model=tr.fit_box({key:v for key,v in data.items() if key[0]!=k})
        for view in C.VIEWS:
            g,_,d,s,rows,y=data[k,view]
            shift=fusion.residual(g,d,s,model)
            after=tabular.adjust(g,shift)
            quality=A.targets(fusion.apply_rows(rows,after),y)["quality"]
            keep=g["score"]>=.008
            x.append(fusion.quality_matrix(g,d,s,keep,shift))
            t.append(quality[keep])
    a=tr.fit_model(np.concatenate(x),np.concatenate(t),False)
    b=tr.fit_box(data)
    return {f"{prefix}_{k}":v for prefix,z in (("box",b),("score",a)) for k,v in z.items()}


def audit_errors(ds,records):
    """Return relative (short,long) center and extent errors for each observed group."""
    pred={}
    idx={}
    labels=None
    for arm,r in records.items():
        if not arm.endswith("_raw"): continue
        ref={};errs={}
        for f in r["frames"]:
            a=groups(f)
            targets=np.asarray(f["targets"]).reshape(-1,5)
            idxs=match(f,a["all"],[.3])[:,0]
            for j,b in enumerate(f["truth"]):
                u=(f["name"],j)
                assert u not in ref
                ref[u]=("slender" if a["slender"][j] else "other",
                        "dominant" if r["names"][int(targets[j,0])]==DOMINANT[ds] else "other_classes")
                q=np.flatnonzero((idxs==j)&(np.asarray(f["scores"])>=.01))
                assert len(q)<=1
                if not len(q): continue
                l,t,w,h=np.asarray(f["boxes"][q[0]])-b
                size=np.asarray(b[2:])-b[:2]
                order=np.argsort(targets[j,3:])
                center=np.abs([(w+l)*.5,(t+h)*.5])/size
                extent=np.abs([w-l,h-t])/size
                errs[u]=np.concatenate((center[order],extent[order]))
        if labels is None: labels=ref
        assert labels==ref
        pred[arm]=errs
    out={}
    for group in ("slender","other"):
        for cls in ("all","dominant","other_classes"):
            keys=sorted(u for u,(g,c) in labels.items() if group==g and (cls=="all" or c==cls))
            common=set(keys).intersection(*(set(z) for z in pred.values()))
            entry=dict(n=len(keys),common=len(common))
            for arm,z in pred.items():
                observed=[u for u in keys if u in z]
                def mean(ids):
                    return (100*np.mean([z[k] for k in sorted(ids)],axis=0)).tolist() if ids else None
                entry[arm]=dict(found=len(observed),missed=len(keys)-len(observed),
                              own_mean=mean(observed),shared_mean=mean(common))
            out[group+"_"+cls]=entry
    return out


def run(ds,verify):
    C.verify(ds)
    f=OUT/(ds+".json")
    if verify:assert f.exists()
    boxes={k:[] for k in ARMS}
    labels=[];folds=[];ps=[]
    for k in range(3):
        q=checked(ds,k)
        ps.extend([q,q.with_suffix(".json"),C.receipt(ds,"student",k,k)])
    for k in range(3):
        trees={};pr=N.prior(ds,k,"aligned")
        for src in ORIGINS:
            work={(j,v):samples(ds,j,src,v) for j in range(3) if j!=k for v in C.VIEWS}
            assert {f["name"] for a in work.values() for f in a[-1]}==set(L.split(ds,"student",k)["train"])
            inputs=tr.inputs(work,pr,"aligned")
            trees[src]=two_fold(inputs)
            del inputs,work
            dest=DIR/ds/f"hold{k}"/(src+".npz")
            if verify: assert dest.exists()
            D.save(dest,trees[src]);ps.append(dest)
        part={};names=None
        for origin in ORIGINS:
            g,_,rows,y=samples(ds,k,origin,"original")
            if names is None:names=y
            assert y==names
            d,s=axis_screen.predictions(g,pr,"aligned")
            for key in ("raw",*ORIGINS):
                z=origin+"_"+key
                a=rows if key=="raw" else fusion.postprocess(g,d,s,trees[key],rows,"both",.75)
                part[z]=score.evaluate(N.run_record(ds,a,y))[0]["score"]
                boxes[z].extend(a)
        base=read_json(R.OUT/(ds+".json"))["folds"][k]["all"]
        for key in ("all","slender","slender_without_dominant"):
            assert abs(part["teacher_teacher"][key]-base[key])<1e-8
        folds.append(part)
        labels.extend(names)
        print(timestamp(),ds,k,[round(part[t]["slender"],3) for t in ARMS],flush=True)
    assert sorted(i["name"] for i in labels)==sorted(L.table(ds))
    records={a:N.run_record(ds,boxes[a],labels) for a in ARMS}
    result={a:score.evaluate(v)[0] for a,v in records.items()}
    first,last=(result[q]["score"] for q in ("student_teacher","student_student"))
    gap={k:last[k]-first[k] for k in first}
    n=sum(z["student_student"]["slender_without_dominant"]>z["student_teacher"]["slender_without_dominant"] for z in folds)
    ok=n>=2 and gap["slender"]>0 and gap["slender_without_dominant"]>0 and gap["all"]>=0
    put(f,dict(lock=digest(LOCK),sources=signed(ps),pooled=result,folds=folds,delta=gap,
         errors=audit_errors(ds,records),error_fields=["short_center","long_center","short_extent","long_extent"],
         positive_folds=n,allowed=bool(ok),training_only=True))
    print(ds,gap,n,ok,flush=True)


if __name__=="__main__":
    at.ready()
    op=sys.argv[1]
    if op=="lock": lock()
    else:
        assert op in ("capture","run","verify") and read_json(LOCK)["files"]==sources()
        for ds in DATA:
            if op=="capture":
                for k in range(3):capture(ds,k)
            else:run(ds,op=="verify")
        if op!="capture":
            ready=all(read_json(OUT/(ds+".json"))["allowed"] for ds in DATA)
            put(OUT/"decision.json",dict(lock=digest(LOCK),validation_used=False,
                 status="eligible_for_nested" if ready else "stop_train_only",
                 reports=signed([OUT/(ds+".json") for ds in DATA])))
            print(read_json(OUT/"decision.json")["status"],flush=True)
