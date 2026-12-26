"""Reconstruct source draws by repeating actual detections. Decompose existing fixed outputs only."""
from scripts.contour_compare import effects as E
from scripts.contour_compare.effects import ROOT,RUNS,Path,sys,np,read_json,digest,json,gzip,SEEDS
from scripts.sensitivity import joint,decision
from scripts.metrics import pool,group_metrics,DOMINANT
from collections import Counter

DOC=E.OUT/"数值分解预设.md"
ARMS=("base","off","move","quality","main")
CHECK=(0,1,7,41,317,1927,4999,5000)
METRICS=("slender","all")
GRID=np.linspace(0.,1.,101)


def draw(r):
    ids=[p["source"] for p in r["frames"]]
    sources=sorted(set(ids))
    assert len(sources)=={"neu":144,"gc10":127}[r["dataset"]]
    idx={n:j for j,n in enumerate(sources)}
    rng=np.random.default_rng(20261214)
    samples=rng.integers(0,len(sources),size=(5000,len(sources)))
    weights=[]
    for k in CHECK:
        if not k: weights.append([1]*len(ids));continue
        histogram=Counter(samples[k-1].tolist())
        weights.append([histogram[idx[s]] for s in ids])
    return np.asarray(weights,dtype=int)


def integrate(x,n):
    if not n or not len(x): return 0.
    hits=np.cumsum(x,dtype=np.int64)
    recall=np.r_[0,hits/n,hits[-1]/n,1.]
    precision=np.r_[1.,hits/np.arange(1,len(x)+1),0.,0.]
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    return np.trapezoid(np.interp(GRID,recall,envelope),GRID)


def literal(r,group,frequency):
    count,ids,cls,_,status=pool(r,group)
    contributions=[]
    samples=[]
    for mult in frequency:
        total=mult@count
        imp=total if group=="slender" else (total>0).astype(int)
        curves=np.zeros((len(total),10))
        for i,n in enumerate(total):
            mask=cls==i
            freq=mult[ids[mask]]
            for j,code in enumerate(status[mask].T):
                use=code!=-2
                expanded=np.repeat(code[use],freq[use])
                curves[i,j]=integrate(expanded>=0,n)
        contributions.append(100*curves*imp[:,None]/imp.sum())
        samples.append(100*np.average(curves,axis=0,weights=imp).mean())
    return np.array(samples),contributions[0]


def record(ds,arm,s,role):
    if arm in ("base","off","main"): return E.records(ds,arm,s,role)
    z=read_json(E.location(ds)/arm/"decision.json")
    row=next(x for x in z["records"] if x["seed"]==s and x["role"]==role)
    f=RUNS/f"contour_{ds}_{arm}_s{s}"/role/"predictions.json.gz"
    assert digest(f)==row["files"][f.name]
    with gzip.open(f,"rt",encoding="utf-8") as stream: r=json.load(stream)
    assert r["sha256"]==row["deployment"] and r["seed"]==s and r["dataset"]==ds
    return r,f


def combination(readings):
    n=0
    def pairs(a,b):
        assert a["scores"]==b["scores"] and a["classes"]==b["classes"]
        return Counter((cls,tuple(x),tuple(y)) for cls,x,y in zip(a["classes"],a["boxes"],b["boxes"],strict=True))
    for a,b,c,d in zip(*(readings[t]["frames"] for t in ARMS[1:]),strict=True):
        assert pairs(a,b)==pairs(c,d)
        n+=len(a["scores"])
    return n


def part(x):
    a,b,c,d=(x[t] for t in ARMS[1:])
    pos=((b-a)+(d-c))/2
    rank=((c-a)+(d-b))/2
    interaction=d-b-c+a
    change=d-a
    np.testing.assert_allclose(pos+rank,change,atol=1e-11,rtol=0)
    return dict(position=pos,ranking=rank,interaction=interaction,combined=change)


def seed_average(array,stream):
    n=len(array)
    rng=np.random.default_rng(np.random.SeedSequence([20261222,stream]))
    idx=rng.integers(n,size=(5000,n))
    w=np.stack([(idx==i).sum(1) for i in range(n)],axis=0)/n
    assert np.allclose(w.sum(0),1)
    return np.einsum("sn,snk->nk",w,array[:,1:,:])


def audit(ds,role):
    root=E.location(ds)
    d=read_json(root/"main/decision.json")
    sources=[DOC,Path(__file__),Path(E.__file__),ROOT/"scripts/metrics.py",Path(joint.__file__),
             ROOT/"scripts/bootstrap.py",root/"main/decision.json",root/"decision.json"]
    baseline=decision.reference_array(role) if ds=="neu" else np.load(root/("reference_"+role+".npy"),allow_pickle=False)
    if ds=="gc10": assert digest(root/("reference_"+role+".npy"))==read_json(root/"reference.json")["results"][role]["curves"]
    curves={"base":baseline}
    for arm in ARMS[1:]:
        p=root/arm/(role+".npy")
        q=p.with_name("decision.json")
        assert digest(p)==read_json(q)["curves"][role] and digest(q)==read_json(root/"decision.json")["signatures"][arm]
        curves[arm]=np.load(p,allow_pickle=False)
        sources.extend([p,q])
    initial=record(ds,"base",42,role)[0]
    names=initial["names"];freq=draw(initial)
    tables={g:{t:[] for t in ARMS} for g in METRICS}
    checks=0;max_error=0.;total_boxes=0
    nbase=5 if ds=="neu" else 3
    for i,s in enumerate(range(42,42+nbase)):
        data={}
        for arm in ARMS if i<3 else ("base",):
            r,p=record(ds,arm,s,role)
            assert E.identity(r)==E.identity(initial) and r["names"]==names
            sources.append(p);data[arm]=r
            for col,key in enumerate(METRICS):
                g,m=group_metrics(r,key)
                nc=np.asarray([g["classes"][k]["n"] for k in names])
                imp=nc if key=="slender" else (nc>0).astype(int)
                a=100*m*imp[:,None]/imp.sum()
                assert abs(a.sum(0).mean()-curves[arm][i,0,col])<1e-8
                if arm in ("main","base"):
                    z,b=literal(r,key,freq)
                    err=np.abs(z-curves[arm][i,list(CHECK),col]).max()
                    max_error=max(max_error,float(err))
                    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
                    checks+=len(CHECK)
                tables[key][arm].append(a)
        if i<3: total_boxes+=combination(data)
    assert max_error<1.e-8
    result={}
    joint_draws=seed_average(curves["main"],1)-seed_average(curves["base"],0)
    for j,key in enumerate(METRICS):
        ref=d["results"][role][key]
        ci=np.quantile(joint_draws[:,j],[.025,.975])
        np.testing.assert_allclose(ci,ref["joint95"],rtol=0,atol=1e-9)
        t={name:np.stack(rows) for name,rows in tables[key].items()}
        means={name:rows.mean(0) for name,rows in t.items()}
        diff=means["main"]-means["base"]
        assert abs(diff.sum(0).mean()-ref["value"])<1e-8
        decomposition=part(means)
        seeds=[part({k:t[k][i] for k in ARMS[1:]}) for i in range(3)]
        contrib={name:float(delta) for name,delta in zip(names,diff.mean(1),strict=True)}
        result[key]=dict(total=ref["value"],joint95=ci.tolist(),class_contributions=contrib,
           dominant=DOMINANT[ds],others_combined=float(sum(v for k,v in contrib.items() if k!=DOMINANT[ds])),
           thresholds=[round(.5+i*.05,2) for i in range(10)],by_iou={k:a.sum(0).tolist() for k,a in means.items()},
           threshold_changes=diff.sum(0).tolist(),position_and_score={k:dict(mean=float(a.sum(0).mean()),
               curve=a.sum(0).tolist(),by_class=dict(zip(names,a.mean(1).tolist(),strict=True)),
               per_seed=[float(z[k].sum(0).mean()) for z in seeds]) for k,a in decomposition.items()})
        print(ds,role,key,round(contrib[DOMINANT[ds]],4),{k:round(z["mean"],4) for k,z in result[key]["position_and_score"].items()},flush=True)
    E.put(E.OUT/ds/f"components_{role}.json",dict(results=result,checked_original_combinations=total_boxes,
         literal_draws=CHECK,literal_metrics=checks,max_abs_error_pp=max_error,
         files={p.relative_to(ROOT).as_posix():digest(p) for p in sources}))
    print("checked",checks,total_boxes,max_error,flush=True)


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    for dataset in sys.argv[1:] or ("neu","gc10"):
        assert dataset in ("neu","gc10")
        for role in joint.ROLES: audit(dataset,role)
