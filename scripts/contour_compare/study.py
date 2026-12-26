"""Apply the predeclared GC10 arms and reference controls. Keep all seed draws independent."""
from scripts.contour_compare import snapshot as src
from scripts.contour_gc import protocol as gc
from scripts.contour_gc.protocol import (ROOT,RUNS,SEEDS,ROLES,joint,signed,read_json,digest,put,np,sys,Path,yaml,hashlib)
from scripts.sensitivity import decision as neu
from scripts.contour import study as original,metrics,budget,statistics as stats
from scripts.metrics import summarize,common_errors
from scripts.train import torch,timestamp
from models.contour import readout
import cv2
from functools import partial

CFG=ROOT/"configs/contour/study.yaml"


def output(ds,model):
    src.name(ds,model,42)
    return gc.OUT if model=="flat" else src.OUT/ds


def lockfile(ds,model): return output(ds,model)/"study_lock.json"


def config(ds,model):
    spec=original.config()
    assert spec["arms"]["main"]["weight"]==.75 and spec["arms"]["main"]["kind"]=="aligned"
    arms=spec["arms"] if model=="flat" else {"main":spec["arms"]["main"]}
    if ds=="gc10":
        for a in arms.values():
            if "weights" in a: a["weights"]=a["weights"].replace("runs/contour_fit/","runs/contour_gc_fit/")
    return dict(dataset=ds,model=model,seeds=list(SEEDS),roles=list(ROLES),arms=arms,split=src.NAMES[ds],
                test_access=False,cr7_access=False,order=spec["order"] if model=="flat" else ["main"])


def sources(ds,model):
    lock=src.lockfile(ds,model)
    assert read_json(lock)["files"]==src.sources(ds,model)
    files=[Path(__file__),Path(src.__file__),Path(gc.__file__),lock,src.DOC,CFG,original.LOCK,
           original.OUT/"main/decision.json",original.OUT/"验证预设.md",Path(original.__file__),
           Path(metrics.__file__),Path(stats.__file__),Path(budget.__file__),Path(neu.__file__),Path(joint.__file__),
           ROOT/"scripts/bootstrap.py",ROOT/"scripts/metrics.py",ROOT/"scripts/mechanism.py",ROOT/"scripts/status.py",
           *[ROOT/f"models/contour/{n}.py" for n in ("axis","evidence","features","forest","fusion","tabular","transverse","readout")]]
    if ds=="gc10":
        files.extend([gc.DOC,gc.REF,gc.OUT/"fit_lock.json",gc.OUT/"fitted.json",gc.OUT/"priors.json",
                      ROOT/"scripts/contour_gc/fit.py",ROOT/"scripts/contour_gc/prior.py"])
        d=gc.OUT
        store=RUNS/"contour_gc_priors"
    else:
        files.extend([neu.REF,original.OUT/"fitted.json",original.OUT/"priors.json",ROOT/"scripts/contour/axis_fit.py"])
        d=original.OUT
        store=RUNS/"contour_priors"
    for s in SEEDS:
        for role in ROLES:
            a=src.STORE/src.name(ds,model,s)/role/"audit.json"
            assert read_json(a)["lock"]==digest(lock)
            files.append(a)
        for kind in (("aligned","transposed","blind") if model=="flat" else ("aligned",)):
            files.extend(store/f"{kind}_s{s}"/q for q in ("last.npz","receipt.json"))
    for fn,h in read_json(d/"fitted.json")["files"].items():
        assert digest(ROOT/fn)==h
        files.append(ROOT/fn)
    return signed(files)


def build(ds,spec,s):
    if ds=="neu":
        fn,cost,signature=original.build(spec,s)
        assert signature==read_json(original.OUT/"main/decision.json")["artifact"][str(s)]
        return fn,cost,signature
    from scripts.contour_gc import prior
    assert ds=="gc10"
    net,trees=None,None
    family=spec["family"]
    provenance=dict(spec=spec)
    if family=="fusion":
        net,r=prior.load(s,spec["kind"])
        provenance["axis"]=r["sha256"]
    if "weights" in spec:
        f=ROOT/spec["weights"].format(seed=s)
        assert f.resolve().parent==RUNS/"contour_gc_fit"
        assert read_json(gc.OUT/"fitted.json")["files"][f.relative_to(ROOT).as_posix()]==digest(f)
        provenance["trees"]=digest(f)
        trees=readout.load_trees(f)
    if family=="off": cost=dict(parameters=0,ops=0)
    else: cost=budget.extra(net,trees,photo=family=="fusion" or spec.get("photo",False))
    tag=hashlib.sha256(joint.serial(provenance)).hexdigest()
    return partial(readout.predict,spec=spec,model=net,trees=trees),cost,tag


def deployment(ds,model,cost):
    ref=src.COST[ds]
    if model=="flat": return budget.validate(cost,gc.DETECTOR,ref)
    total=[ref[0]+cost["parameters"],ref[1]+cost["ops"]]
    return dict(base=list(ref),reference=list(ref),cost=cost,total=total,
                reduction=[100*(1.-v/b) for v,b in zip(total,ref,strict=True)])


def lock(ds,model):
    plan=config(ds,model)
    lock=lockfile(ds,model)
    assert not lock.exists() and not any((lock.parent/k/"decision.json").exists() for k in plan["order"])
    if ds=="neu":
        original.verify()
        assert neu.reference_array("best").shape==(5,5001,2)
    else:
        from scripts.contour_gc import fit
        fit.verify()
        gc.baseline("best")
    for s in SEEDS:
        for role in ROLES: src.confirm(ds,model,s,role)
        for arm in plan["order"]: deployment(ds,model,build(ds,plan["arms"][arm],s)[1])
    put(lock,dict(plan,files=sources(ds,model),created=timestamp()))
    print(digest(lock),flush=True)


def check(ds,model):
    a=read_json(lockfile(ds,model))
    assert a["files"]==sources(ds,model)
    assert {k:v for k,v in a.items() if k not in ("files","created")}==config(ds,model)
    return a


def bare(ds,role):
    return gc.baseline(role) if ds=="gc10" else neu.reference_array(role)[:3]


def weighted(ds,model,arm,role):
    if (ds,model)==("neu","flat"):
        folder=original.OUT/arm
        lock=original.LOCK
    else:
        folder=output(ds,model)/arm
        lock=lockfile(ds,model)
    d=read_json(folder/"decision.json")
    assert d["study"]==digest(lock) and d["curves"][role]==digest(folder/f"{role}.npy")
    a=np.load(folder/f"{role}.npy",allow_pickle=False)
    assert a.shape==(3,5001,2) and d["seeds"]==list(SEEDS)
    return a


def extended(rows):
    table=stats.secondary(rows)
    all_rows=[r["groups"] for r in rows]
    if "macro9" in all_rows[0]["all"]:
        table["all"]["macro9_without_pit"]=100*stats.mean([a["all"]["macro9"] for a in all_rows])
        table["all"]["macro9_without_weld"]=stats.mean([r["ap"] for k,r in table["all"]["classes"].items() if k!="welding_line"])
        for key in ("unseen_all","unseen_slender","unseen_other"):
            subset=[a[key] for a in all_rows]
            values={u:stats.mean([v.get(u) for v in subset]) for u in ("macro_ap","weighted_ap","without_dominant","r50")}
            table[key]=dict(n=subset[0]["n"],**{k:None if v is None else 100*v for k,v in values.items()})
    for key in ("all","slender","other"):
        table[key]["r50_at_025"]=100*stats.mean([r[key]["r50"] for r in all_rows])
        table[key]["macro_ap50"]=100*stats.mean([r[key]["macro_ap50"] for r in all_rows])
        table[key]["macro_ap75"]=100*stats.mean([r[key]["macro_ap75"] for r in all_rows])
    return table


def title(ds,model,arm,s):
    assert s in SEEDS and arm in config(ds,model)["arms"]
    return f"contour_{ds}_{arm}_s{s}" if model=="flat" else f"contour_{ds}_r0_main_s{s}"


def write_array(f,x,verify):
    if f.exists() or verify: np.testing.assert_array_equal(np.load(f,allow_pickle=False),x)
    else:
        with f.open("xb") as dst: np.save(dst,x,allow_pickle=False)
    return digest(f)


def arm_result(plan,arm,verify):
    ds,model=plan["dataset"],plan["model"]
    folder=output(ds,model)/arm
    lock=digest(lockfile(ds,model))
    if verify: assert (folder/"decision.json").is_file() and (folder/"secondary.json").is_file()
    folder.mkdir(exist_ok=True)
    arrays={r:[] for r in ROLES}
    sec={r:[] for r in ROLES}
    ref={r:[] for r in ROLES}
    arts={};budgets={};records=[]
    for i,s in enumerate(SEEDS):
        infer,cost,tag=build(ds,plan["arms"][arm],s)
        arts[str(s)]=tag
        budgets[str(s)]=deployment(ds,model,cost)
        for role in ROLES:
            orig,receipt,obs=src.observed(ds,model,s,role)
            assert [receipt["parameters"],receipt["ops"]]==budgets[str(s)]["base"]
            name=title(ds,model,arm,s)
            model_id=hashlib.sha256(joint.serial(dict(detector=orig["sha256"],artifact=tag,arm=arm,study=lock))).hexdigest()
            rows=infer(obs)
            r,z=metrics.metric_record(orig,rows,model_id,name)
            a,missing=metrics.curves(r,z)
            if arm=="off" or model=="r0":
                old=summarize(orig)
                if model=="r0":
                    b,_=metrics.curves(orig,old)
                    np.testing.assert_allclose(b,bare(ds,role)[i],rtol=0,atol=1e-10)
                else:
                    assert z["groups"]==old["groups"]
                    assert all(x["boxes"]==y["boxes"] and x["scores"]==y["scores"] for x,y in
                               zip(r["frames"],orig["frames"],strict=True))
            dest=RUNS/name/role
            if verify: assert all((dest/q).is_file() for q in ("predictions.json.gz","metrics.json"))
            dest.mkdir(parents=True,exist_ok=True)
            src.dump_records(dest/"predictions.json.gz",r)
            put(dest/"metrics.json",z)
            arrays[role].append(a)
            sec[role].append(dict(z,names=r["names"]))
            ref[role].append(dict(read_json(RUNS/src.name(ds,"r0",s)/joint.FOLDER[role]/"metrics.json"),names=r["names"]))
            records.append(dict(name=name,seed=s,role=role,epoch=receipt["epoch"],detector=orig["sha256"],
                deployment=model_id,slender=a[0,0],all=a[0,1],missing=missing,native_ap_error=z["max_native_ap_error"],
                matched=common_errors(orig,r),files={q:digest(dest/q) for q in ("predictions.json.gz","metrics.json")}))
            print(ds,model,arm,s,role,a[0].round(5).tolist(),flush=True)
    arrays={r:np.stack(v) for r,v in arrays.items()}
    curves={r:write_array(folder/f"{r}.npy",a,verify) for r,a in arrays.items()}
    put(folder/"budget.json",budgets)
    put(folder/"secondary.json",{r:dict(baseline=extended(ref[r]),candidate=extended(sec[r])) for r in ROLES})
    if model=="flat":
        outcome=gc.decision(arrays,list(budgets.values()))
    else:
        outcome=dict(results={r:joint.compare(arrays[r],bare(ds,r)) for r in ROLES},status="reference_control")
    put(folder/"decision.json",dict(**outcome,records=records,seeds=SEEDS,roles=ROLES,arm=arm,model=model,
         dataset=ds,study=lock,artifact=arts,curves=curves,replicates=5000,
         budget=digest(folder/"budget.json"),secondary=digest(folder/"secondary.json")))
    print(arm,outcome["status"],[outcome["results"]["best"][k]["value"] for k in joint.KEYS],flush=True)


def series(ds,model,verify):
    plan=check(ds,model)
    folder=output(ds,model)
    for arm in plan["order"]:
        if verify or not (folder/arm/"decision.json").exists(): arm_result(plan,arm,verify)
        for role in ROLES: weighted(ds,model,arm,role)
    if model=="flat":
        controls={k:{r:joint.compare(weighted(ds,model,"main",r),weighted(ds,model,k,r)) for r in ROLES}
                  for k in plan["order"] if k!="main"}
        put(folder/"controls.json",controls)
    main=read_json(folder/"main/decision.json")
    put(folder/"decision.json",dict(study=main["study"],status=main["status"],arms=plan["order"],
        signatures={k:digest(folder/k/"decision.json") for k in plan["order"]}))
    print(main["status"],flush=True)


def compare(ds):
    a={r:joint.compare(weighted(ds,"flat","main",r),weighted(ds,"r0","main",r)) for r in ROLES}
    put(src.OUT/ds/"compact_minus_full.json",dict(results=a,source=digest(src.DOC),
        compact=digest((original.OUT if ds=="neu" else gc.OUT)/"main/decision.json"),
        full=digest(src.OUT/ds/"main/decision.json")))
    print(ds,[(r,k,a[r][k]["value"],a[r][k]["joint95"]) for r in ROLES for k in joint.KEYS],flush=True)


if __name__=="__main__":
    assert sys.dont_write_bytecode and __debug__ and Path.cwd()==ROOT
    torch.set_num_threads(2);cv2.setNumThreads(1)
    action,ds,model=sys.argv[1:]
    if action=="lock": lock(ds,model)
    elif action in ("run","verify"): series(ds,model,action=="verify")
    elif action=="compare" and model=="r0": compare(ds)
    else: raise SystemExit("lock/run/verify/compare, neu/gc10, flat/r0")
