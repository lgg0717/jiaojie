"""Supplementary validation check of simple axis-extension hypotheses, no tuning."""
from scripts.contour_compare import snapshot as src, study
from scripts.contour_compare.snapshot import (ROOT,RUNS,OUT,SEEDS,ROLES,Path,sys,np,digest,read_json,put,
                                              signed,torch,timestamp,joint,summarize)
from scripts.crossfit import folds,samples
from scripts.contour import metrics
from scripts.contour_gc import prior,partition as part
from models import contour_rules
import cv2

DIR=OUT/"rules"
LOCK=DIR/"lock.json"
MODES=("span70","template")


def inputs():
    return signed([Path(__file__),Path(contour_rules.__file__),Path(metrics.__file__),Path(study.__file__),
        Path(src.__file__),Path(prior.__file__),Path(samples.__file__),Path(folds.__file__),Path(part.__file__),
        folds.MANIFEST,part.FOLDS,ROOT/"scripts/metrics.py",ROOT/"scripts/sensitivity/joint.py",
        ROOT/"scripts/bootstrap.py",ROOT/"models/contour/features.py",ROOT/"models/contour/tabular.py",
        ROOT/"reports/contour_nested/验证设计.md",OUT/"画幅对照预设.md"])


def plans():
    n=folds.verify()
    g=part.table(True)
    return dict(neu=contour_rules.template(samples.annotations(sorted(n)),6),
                gc10=contour_rules.template(prior.annotations(sorted(g)),10))


def origin(ds,model,s,role):
    if (ds,model)==("neu","flat"):
        path=RUNS/f"contour_source/xr_neu_flat_s{s}"/role
    else: path=src.STORE/src.name(ds,model,s)/role
    r=src.records(path/"predictions.json.gz")
    check=read_json(path/"audit.json")
    assert check["weight"]==r["sha256"] and check["files"]["predictions.json.gz"]==digest(path/"predictions.json.gz")
    assert src.identity(r)==src.identity(src.archive(ds,s,role))
    return r,path


def run(ds,model):
    plan=read_json(LOCK)
    assert plan["files"]==inputs() and plan["templates"]==plans()
    assert ds in ("neu","gc10") and model in ("r0","flat")
    spec=plan["templates"][ds]
    dest=DIR/f"{ds}_{model}"
    a={kind:{role:[] for role in ROLES} for kind in MODES}
    logs=[]
    files={}
    for s in SEEDS:
        for role in ROLES:
            r,path=origin(ds,model,s,role)
            files.update(signed([path/"audit.json",path/"predictions.json.gz"]))
            raw=[np.column_stack((np.asarray(f["boxes"]).reshape(-1,4),f["scores"],f["classes"])).astype(np.float32) for f in r["frames"]]
            win=np.broadcast_to(src.INPUT[ds][1],(len(raw),4))
            for kind in MODES:
                pred,n=contour_rules.extend(raw,win,kind,spec)
                assert all(np.array_equal(x[:,4:],y[:,4:]) for x,y in zip(raw,pred,strict=True))
                u,z=metrics.metric_record(r,pred,digest(LOCK),r["name"]+"_"+kind)
                values,_=metrics.curves(u,z)
                a[kind][role].append(values)
                logs.append(dict(seed=s,role=role,mode=kind,changes=n,groups=z["groups"],error=z["max_native_ap_error"]))
                print(ds,model,kind,s,role,n,values[0].round(4).tolist(),flush=True)
    results={}
    for kind in MODES:
        results[kind]={}
        for role in ROLES:
            x=np.stack(a[kind][role])
            main=study.weighted(ds,model,"main",role)
            off=study.bare(ds,role) if model=="r0" else study.weighted(ds,model,"off",role)
            results[kind][role]=dict(main_minus_rule=joint.compare(main,x),rule_minus_raw=joint.compare(x,off))
    put(dest/"results.json",dict(lock=digest(LOCK),dataset=ds,model=model,policy=spec,outputs=logs,sources=files,comparisons=results))


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if sys.argv[1:]==["lock"]:
        assert not DIR.exists()
        put(LOCK,dict(files=inputs(),templates=plans(),created=timestamp(),seeds=SEEDS,arms=MODES,roles=ROLES))
        print(digest(LOCK),read_json(LOCK)["templates"],flush=True)
    else:
        run(*sys.argv[1:])
