"""Hold the unmodified detection assignment fixed while comparing decoder coordinates."""
from scripts.steel_v3 import gain_formal as F
from scripts.steel_v3.gain_formal import C,B,R,M,H,T,S,A,ST,OUT,LOCK,RUN
from scripts import metrics as MM
from scripts.bootstrap import bootstrap_counts
from pathlib import Path
import sys,numpy as np,torch
ARMS=("student","clip","full","absolute","direct","blind","exchange","additive","no_guard")
INDEX=OUT/"matched_lock.json"
FIELDS=("iou","short_center","short_span","long_center","long_span","hit_fraction")

def register():
    T.check("neu","outer")
    C.lock(INDEX,[Path(__file__),OUT/"同框核验约定.md",LOCK,Path(MM.__file__),
        Path(F.__file__),Path(H.__file__),C.ROOT/"scripts/bootstrap.py",
        C.ROOT/"scripts/contour_nested/score.py"],arms=ARMS,keys=FIELDS,primary_pair=["full","clip"],
        paired_only=True,best=True,confidence=.25,matching=.3)

def xyxy(y):
    c=y[...,:2];h=y[...,2:4]*.5
    return torch.cat((c-h,c+h),-1)
def fields(box,truth,swapped):
    m=(box-truth).reshape(2,2)
    w=truth[2:]-truth[:2]
    center=np.abs(m.mean(0))/w
    size=np.abs(m[0]-m[1])/w
    iou=C.iou(truth,box)[0,0]
    s=int(swapped);l=1-s
    return [float(iou),float(center[s]),float(size[s]),float(center[l]),float(size[l]),
            float((iou>=np.linspace(.50,.95,10,dtype=np.float32)).mean())]

def measure(f,orig,pre,adjusted,main):
    tags=MM.groups(f)
    hit=MM.match(f,tags["all"],[.3])[:,0]
    keep=orig[:,4]>=.25
    found=[]
    for i,gt in enumerate(f["truth"]):
        cls=int(f["targets"][i][0])
        t=dict(name=f["name"],index=i,cls=cls,group="other" if not tags["slender"][i] else ("major" if cls==main else "rest"))
        found.append(t)
        ids=np.flatnonzero(keep&(hit==i))
        if not len(ids):continue
        assert len(ids)==1
        n=ids[0];gt=np.array(gt)
        candidates=np.flatnonzero((pre[:,4+cls]==orig[n,4])&(np.abs(pre[:,:4]-orig[n,:4]).max(1)<.0002))
        t.update(peak64=bool(len(candidates)),score=float(orig[n,4]),anchor=int(candidates[0]) if len(candidates) else -1)
        swapped=f["targets"][i][3]>f["targets"][i][4]
        changes={}
        for a in ARMS:
            box=orig[n,:4] if a=="student" or t["anchor"]<0 else adjusted[a][t["anchor"]]
            changes[a]=fields(box,gt,swapped)
        t["fields"]=changes
    return found

@torch.inference_mode()
def capture(ds,outer,k,s,deps):
    if outer:
        weight=C.R/f"nested_{ds}_student{k}/weights/last.pt"
        names,o,c=C.training_obs(ds,k,"student")
        assert C.sha(weight)==C.load(c.parent/"receipt.json")["model"]
        deps.extend((c,c.parent/"receipt.json"))
        expected=[r[:n] for r,n in zip(o["native"],o["count"],strict=True)]
        label=C.labels(ds,names)
        ref=C.record(ds,label,expected)
        tab,images=B.table(ds)
        assert names==[f["name"] for f in ref["frames"]]
    else:
        weight=A.P.checkpoint(ds,s,"flat","best")/"weights/best.pt"
        ref=S.check_reference(ds,s,"best")
        assert C.sha(weight)==ref["sha256"]
        expected=S.as_rows(ref);names=[f["name"] for f in ref["frames"]]
        deps.append(R.ref(ds,"best","student",s))
    deps.append(weight)
    m={a:T.restore(ds,k,s,a) for a in M.TYPES}
    for a in M.TYPES:
        p=T.receipt(ds,k,s,a);deps.extend((p,p.with_suffix(".npz")))
    net,_=F.load_checkpoint(weight,device="cuda:0",fuse=True)
    net.float().eval().requires_grad_(False)
    rows=[];verify=[]
    for i in range(0,len(names),8):
        ns=names[i:i+8]
        x=B.pixels(ds,ns,tab,images) if outer else A.V.tensor([A.get(ds,n) for n in ns],ds,"cuda:0")
        y=net(x)[0];A.exact(H.nms(y.clone()),expected[i:i+8])
        local=m["gain"].localize(y,x)
        ids=local[0]
        raw=local[2]
        pre=torch.cat((xyxy(raw),raw[...,4:]),-1).cpu().numpy()
        go={}
        for a in ARMS[1:]:
            z=m[a](y,x) if a in m else m["gain"].emit(y,local,a)
            if a=="full":verify.extend(H.nms(z.clone()))
            q=z.transpose(1,2).gather(1,ids.unsqueeze(-1).expand(-1,-1,4))
            go[a]=xyxy(q).cpu().numpy()
        for j in range(len(ns)):
            rows.extend(measure(ref["frames"][i+j],expected[i+j],pre[j],{a:w[j] for a,w in go.items()},len(C.NAMES[ds])-1))
    if outer:
        path=H.path(ds,k,"full");cached=H.rows(path,names)
    else:
        path=R.target(RUN,ds,"best",s,"full");cached=S.as_rows(C.readgz(path))
    deps.append(path)
    A.exact(cached,verify)
    print(ds,k,s,len(rows),"fixed detections rechecked",flush=True)
    return rows

def stats(blocks,names,counts):
    mapping={n:k for k,n in enumerate(names)}
    ns=len(blocks)
    grid=np.random.default_rng(121297).integers(0,ns,(5000,ns))
    out={}
    for group,keys in {"slender":("rest","major"),"other":("other",),"residual":("rest",),"dominant":("major",)}.items():
        sets=[[r for r in block if r["group"] in keys] for block in blocks]
        subset=[[r for r in block if "fields" in r] for block in sets]
        source=np.array([sum(int(r["peak64"]) for r in block) for block in subset])
        xs=[np.asarray([mapping[r["name"]] for r in block],int) for block in subset]
        weights=[counts[:,ix].astype(float) for ix in xs]
        nt=[len(block) for block in sets];nm=[len(block) for block in subset]
        doc=out[group]=dict(per_run=dict(labels=nt,matched=nm,peak64=source),means={},comparisons={})
        if min(nm)==0:continue
        curves={};observed={}
        for a in ARMS:
            data=[np.array([t["fields"][a] for t in rows]) for rows in subset]
            curve=np.stack([(w@d)/np.maximum(w.sum(1,keepdims=True),1) for w,d in zip(weights,data,strict=True)])
            for i,w in enumerate(weights):curve[i,w.sum(1)==0]=np.nan
            curves[a]=curve;observed[a]=data
            doc["means"][a]=dict(zip(FIELDS,curve[:,0].mean(0),strict=True))
        for a in ARMS:
            if a=="full":continue
            v=curves["full"]-curves[a]
            samples=v[grid,np.arange(1,5001)[:,None]].mean(1)
            ok=np.isfinite(samples).all(1)
            delta=np.concatenate([d[:,0]-r[:,0] for d,r in zip(observed["full"],observed[a],strict=True)])
            doc["comparisons"][a]=dict(valid=int(ok.sum()),gain=int((delta>1e-5).sum()),damage=int((delta< -1e-5).sum()),
                unchanged=int((np.abs(delta)<=1e-5).sum()),full_minus_control=dict(zip(FIELDS,v[:,0].mean(0),strict=True)),
                interval=dict(zip(FIELDS,np.percentile(samples[ok],[2.5,97.5],axis=0).T,strict=True)))
    return out

def run(ds,level,verify):
    assert level in ("outer","best")
    outer=level=="outer"
    T.check(ds,"outer" if outer else "full")
    C.check(C.load(INDEX)["files"])
    gate=OUT/ds/("screen.json" if outer else "formal.json")
    C.check(C.load(gate)["files"])
    deps=[gate,INDEX];blocks=[]
    if outer:
        names,counts,_=H.S.samples(ds)
    else:
        ref=C.readgz(R.ref(ds,"best","student",42))
        counts=bootstrap_counts(ref);names=[f["name"] for f in ref["frames"]]
    for i in range(3):
        path=RUN/ds/f"fixed_{level}_{i}.json"
        if not verify:
            rows=capture(ds,outer,i if outer else None,912+i if outer else 42+i,deps)
            C.save(path,rows)
        blocks.append(C.load(path));deps.append(path)
    if outer:blocks=[sum(blocks,[])]
    p=OUT/ds/f"fixed_{level}.json"
    if verify:
        index=C.load(p)["files"];C.check(index)
    else:index=C.hashes(deps)
    results=stats(blocks,names,counts)
    C.save(p,dict(group=results,files=index,mode=level,paired=True,diff="full minus each control"))
    x=results["slender"];print(x["per_run"],{a:round(z["iou"],5) for a,z in x["means"].items()},flush=True)
if __name__=="__main__":
    T.init()
    if sys.argv[1]=="lock":register()
    elif sys.argv[1] in ("run","verify"):run(*sys.argv[2:],sys.argv[1]=="verify")
    else:raise ValueError(sys.argv[1])
