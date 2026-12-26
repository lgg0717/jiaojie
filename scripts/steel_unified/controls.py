"""Post-decision explanatory controls and complete non-weld instance accounting."""
from scripts.steel_unified import study as B
from scripts.steel_unified.study import T,C,S,ST,A,U,K,OUT,RUN,DS,np,torch,sys,Path
from scripts import metrics as M
import csv,io
LOCK=OUT/"controls_lock.json"
ARMS=("teacher_u","geometry","priority")
def inputs():
    files=[Path(__file__),OUT/"补充对照预设.md",B.LOCK,Path(M.__file__)]
    for d in DS:
        files.extend([OUT/d/"best.json",RUN/d/"best/curves.npz",T.T.path(d,None)/"ordinary.npz"])
        files.extend(S.baseline(d,"r0",s,"best") for s in C.SEEDS)
    return files
@torch.inference_mode()
def controls(d):
    config=B.permit()
    win=C.WINDOW[d]
    bank=T.T.load(d,"ordinary")
    kernel=K.Kernel()
    reports={};paths=[]
    for s in C.SEEDS:
        r=C.readgz(S.baseline(d,"r0",s,"best"))
        h=S.check_reference(d,s,"best")
        assert ST.EF.identity(r)==ST.EF.identity(h)
        t=S.as_rows(r);b=S.as_rows(h)
        net,trees,_=B.attach(d,s)
        out={k:[] for k in ARMS}
        for j in range(0,len(t),8):
            imgs=[A.get(d,f["name"]) for f in h["frames"][j:j+8]]
            x=A.V.tensor(imgs,d,"cuda:0")
            im=B.thumb(x,win).cpu().numpy()
            y=t[j:j+8]
            z=U.update(y,win,im,net,trees,kernel)
            out["teacher_u"].extend(U.E.apply(y,win,z,**config))
            out["geometry"].extend(U.E.infer(b[j:j+8],win,None,bank,**config))
            out["priority"].extend(U.P.process(a,win,config["ratio"]) for a in b[j:j+8])
        for k,v in out.items():
            f=B.path(d,"explain",s,k)
            origin=r if k=="teacher_u" else h
            B.dump(f,origin,v)
    main=B.curves(RUN/d/"best/curves.npz","unified")
    for k in ARMS:
        files=[B.path(d,"explain",s,k) for s in C.SEEDS]
        names,a,g=B.measure(d,files)
        reports[k]=dict(readout=g,unified_minus_control=ST.compare(main,a,names))
        paths.extend(files)
        print(d,k,[round(float(a[z][:,0].mean()),3) for z in ST.KEYS],flush=True)
    C.save(OUT/d/"controls.json",dict(locks=[C.sha(LOCK),C.sha(B.LOCK)],outcomes=reports,files=C.hashes(paths)))
def cases():
    d="gc10"
    unseen=set(C.load(C.ROOT/"reports/support.json")[d]["val_unseen_sources"])
    ref=C.readgz(S.baseline(d,"r0",42,"best"))
    rows=[];counts={};paths=[]
    for rec in ref["frames"]:
        truth=np.asarray(rec["targets"]).reshape(-1,5)
        for i in np.flatnonzero(M.groups(rec)["slender"] & (truth[:,0]!=9)):
            label,x,y,w,h=truth[i]
            rows.append(dict(image=rec["name"],coil=rec["source"],seen=rec["name"] not in unseen,index=int(i),
                       label=ref["names"][int(label)],x=x,y=y,w=w,h=h,ar=max(w,h)/min(w,h)))
    assert len(rows)==23
    for arm in ("r0","v1","joint","unified"):
        stat=[]
        for s in C.SEEDS:
            p=B.path(d,"best",s,arm) if arm=="unified" else S.file(d,"flat","best",arm,s)
            paths.append(p)
            r=C.readgz(p)
            assert ST.EF.identity(r)==ST.EF.identity(ref)
            matches={};fp=0
            for f in r["frames"]:
                hit=M.match(f,M.groups(f)["all"],[.5,.75])[np.asarray(f["scores"])>=.25]
                matches[f["name"]]=hit
                fp+=int((hit[:,0]<0).sum())
            stat.append(fp)
            for row in rows:
                for j in (0,1):
                    row[f"{arm}_{s}_iou{50+25*j}"]=int(row["index"] in matches[row["image"]][:,j])
        for row in rows:
            for t in (50,75):
                row[f"{arm}_hits{t}"]=sum(row[f"{arm}_{s}_iou{t}"] for s in C.SEEDS)
        counts[arm]=dict(false_alarms=stat,**{f"hits{t}":sum(y[f"{arm}_hits{t}"] for y in rows) for t in (50,75)})
    by_state={}
    for seen in (True,False):
        y=[r for r in rows if r["seen"]==seen]
        by_state["seen" if seen else "unseen"]=dict(n=len(y),coils=len({r["coil"] for r in y}),
           hits={k:sum(r[f"{k}_hits50"] for r in y) for k in counts})
    for r in rows:r["change50"]=r["unified_hits50"]-r["r0_hits50"]
    outcome={k:int(np.sum(np.sign([r["change50"] for r in rows])==s)) for k,s in (("better",1),("equal",0),("worse",-1))}
    out=io.StringIO(newline="")
    obj=csv.DictWriter(out,fieldnames=list(rows[0]));obj.writeheader();obj.writerows(rows)
    p=OUT/d/"nonweld.csv";data=out.getvalue().encode("utf-8-sig")
    if not p.exists():
        with p.open("xb") as f:f.write(data)
    assert p.read_bytes()==data
    C.save(OUT/d/"nonweld.json",dict(lock=C.sha(LOCK),change=outcome,counts=counts,coverage=by_state,
           n=len(rows),images=len({z["image"] for z in rows}),coils=len({z["coil"] for z in rows}),files=C.hashes(paths+[p])))
    print(outcome,counts,by_state,flush=True)
if __name__=="__main__":
    T.init()
    if sys.argv[1]=="lock":C.lock(LOCK,inputs(),arms=ARMS,seeds=C.SEEDS,role="best",explanatory=True)
    else:
        assert sys.argv[1] in ("run","verify")
        C.check(C.load(LOCK)["files"])
        for d in DS:controls(d)
        cases()
