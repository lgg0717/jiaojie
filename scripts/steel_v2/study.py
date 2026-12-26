"""Precommitted evaluation. Detector inputs, calibration and validation labels are kept separate."""
from scripts.steel_v2 import common as C,fit as T,confirm as H,package as P,statistics as ST
from models.steel_v2 import native as N,edges as E,priority as PR
import numpy as np
from pathlib import Path
import sys,hashlib
OUT=C.OUT/"study"
STORE=C.RUN/"study"
PLAN=C.OUT/"二版比较预设.md"
ROLES=("best","last")
SAVED=("r0","v1","student")
NEW=("joint","ordinary","no_priority","priority_only","move","rank","teacher_joint")
def paths(ds,version):
    assert ds in T.DS and (version=="flat" or (ds=="gc10" and version=="rare"))
    return OUT/version/ds,STORE/version/ds

def origin_folder(ds,s):
    return C.R/(f"contour_source/xr_neu_flat_s{s}" if ds=="neu" else f"contour_compare_source/flat_gc10_recovery_s{s}")

def baseline(ds,arm,s,role):
    assert role in ROLES and arm in SAVED
    if arm=="student":
        return origin_folder(ds,s)/role/"predictions.json.gz"
    if arm=="r0":return C.R/f"{ds}_r0_s{s}"/ST.joint.FOLDER[role]/"predictions.json.gz"
    return C.R/f"contour_{ds}_main_s{s}"/role/"predictions.json.gz"

def inputs(ds,version):
    d,r=paths(ds,version)
    files=[Path(__file__),PLAN,Path(ST.__file__),Path(P.__file__),Path(H.__file__),H.LOCK,
         T.OUT/ds/"full.json",T.OUT/ds/"train_native.json",T.LOCK,C.SNAPSHOT,
         *[T.path(ds,None)/q for q in ("hit.npz","ordinary.npz","fit.json")],
         C.ROOT/"scripts/contour/metrics.py",C.ROOT/"scripts/metrics.py",C.ROOT/"scripts/bootstrap.py",
         C.ROOT/"scripts/sensitivity/joint.py",C.ROOT/"scripts/contour_compare/effects.py",
         C.ROOT/"scripts/contour/source.py",C.ROOT/"scripts/steel_v2/test_runtime.py",
         C.ROOT/"models/steel_v2/runtime.py",C.ROOT/"scripts/mechanism.py",C.ROOT/"reports/support.json",
         C.ROOT/"evidence/baseline.json",C.ROOT/f"configs/{ds}.yaml",C.ROOT/"reports/protocol/R0五种子比较预设.md",
         C.ROOT/"reports/contour_gc/跨库预设.md",C.ROOT/"reports/contour/decision.json",
         C.ROOT/"reports/contour_gc/decision.json",Path(N.__file__),N.SOURCE,N.dest()/N.LIB]
    files.extend(C.ROOT/".venv/Lib/site-packages/ultralytics"/q for q in ("utils/nms.py","utils/metrics.py",
         "models/yolo/detect/val.py","engine/validator.py"))
    index=C.load(C.SNAPSHOT)["files"]
    full=ST.joint.FIVE if ds=="neu" else C.SEEDS
    for role in ROLES:
        for arm in SAVED:
            for s in full if arm=="r0" else C.SEEDS:
                f=baseline(ds,arm,s,role)
                assert C.sha(f)==index[f.relative_to(C.ROOT).as_posix()]
                files.append(f)
        for s in C.SEEDS:
            p=P.folder(ds,s,version,role)
            files.extend(p/q for q in ("manifest.json","detector.npz","trees.npz"))
            files.extend([origin_folder(ds,s)/role/"audit.json",P.checkpoint(ds,s,version,role)/f"weights/{role}.pt"])
    if version=="rare":
        f=C.OUT/"rare/formal_lock.json"
        files.append(f)
        files.extend(C.OUT/f"rare/formal{s}.json" for s in C.SEEDS)
        files.append(paths(ds,"flat")[0]/"result.json")
    return {**H.sources(),**C.hashes(files)}

def lock(ds,version):
    d,r=paths(ds,version)
    assert not d.exists() and not r.exists()
    assert C.load(H.LOCK)["files"]==H.sources() and T.checked()
    if version=="rare":assert C.load(C.OUT/"rare/formal_lock.json")["authorized_by_train_screen"]
    C.lock(d/"lock.json",[C.ROOT/q for q in inputs(ds,version)],seeds=C.SEEDS,roles=ROLES,
       primary="best",reps=5000,selected=T.config(),arms=list(SAVED+NEW),version=version,
       extra_compared_to_flat=version=="rare",is_development=True,source_gate=H.LOCK)

def admitted(ds,version):
    d,_=paths(ds,version)
    a=C.load(d/"lock.json")
    assert a["files"]==inputs(ds,version) and a["primary"]=="best"
    j=C.load(H.OUT/f"{ds}.json")
    assert j["only_train"] and j["lock"]==C.sha(H.LOCK)
    if not j["continue_joint"]:return False
    if version=="rare":
        assert C.load(C.OUT/"rare/formal_lock.json")["authorized_by_train_screen"]
    return True

def as_rows(run):
    return [np.column_stack((np.asarray(f["boxes"]).reshape(-1,4),f["scores"],f["classes"])).astype(np.float32)
            for f in run["frames"]]

def check_reference(ds,s,role):
    folder=origin_folder(ds,s)/role
    audit=C.load(folder/"audit.json")
    assert audit["files"]["predictions.json.gz"]==C.sha(folder/"predictions.json.gz")
    a=C.readgz(folder/"predictions.json.gz")
    assert a["dataset"]==ds and a["names"]==C.NAMES[ds] and a["seed"]==s
    assert a["sha256"]==audit["weight"]==C.sha(P.checkpoint(ds,s,"flat",role)/f"weights/{role}.pt")
    assert [x["shape"] for x in a["frames"]]==[list(C.SHAPE[ds])]*len(a["frames"])
    return a

def deployment_id(ds,s,role,version,arm):
    d,_=paths(ds,version)
    return hashlib.sha256(f"{C.sha(d/'lock.json')}:{ds}:{s}:{role}:{version}:{arm}".encode()).hexdigest()

def from_rows(r,x,code,name,student):
    from scripts.contour.metrics import metric_record
    o=dict(r,frames=[dict(f,tal=[]) for f in r["frames"]],sha256=student)
    run,summary=metric_record(o,x,code,name)
    run["tal_source"]="No assignment diagnostics included for this detector readout."
    return run

def native_model(ds,s,role,version,r):
    from models.steel_v2 import runtime as V
    from scripts.steel_v2.test_runtime import image
    import torch
    d=P.folder(ds,s,version,role)
    m=V.Detector(d,"cuda:0",graph=False,use_native=False)
    code=m.meta["source"]
    groups=[]
    with torch.inference_mode():
        for i in range(0,len(r["frames"]),8):
            batch=[image(ds,z["name"],"val" if ds=="neu" else "valid") for z in r["frames"][i:i+8]]
            x=V.tensor(batch,ds,"cuda:0")
            groups.extend(V.reference(m.compute(x)))
    info=dict(r,epoch=m.meta["epoch"],arguments=dict(r["arguments"],model=str(P.checkpoint(ds,s,version,role)/f"weights/{role}.pt")))
    return from_rows(info,groups,code,f"{version}_{ds}_s{s}_{role}",code)

def candidate(ds,s,role,version,verify):
    from scripts.contour.source import dump_records
    d,store=paths(ds,version)
    folder=store/role/f"s{s}"
    folder.mkdir(parents=True,exist_ok=True)
    banks={tag:T.load(ds,tag) for tag in T.TYPES}
    kernel=N.Kernel(banks["hit"])
    a=check_reference(ds,s,role)
    r0=C.readgz(baseline(ds,"r0",s,role))
    assert ST.EF.identity(a)==ST.EF.identity(r0)
    if version=="rare":
        p=folder/"student.json.gz"
        if verify:assert p.is_file()
        a=native_model(ds,s,role,version,a)
        dump_records(p,a)
    b=as_rows(a)
    t=as_rows(r0)
    groups={k:[] for k in NEW}
    for i in range(0,len(b),32):
        x=H.predict(ds,b[i:i+32],banks)
        x["teacher_joint"]=H.predict(ds,t[i:i+32],banks)["joint"]
        for k in NEW:groups[k].extend(x[k])
    for x,y in zip(b,groups["joint"],strict=True):
        np.testing.assert_array_equal(kernel.process(x,C.WINDOW[ds],2,.5),y)
    for arm in NEW:
        z=folder/(arm+".json.gz")
        if verify:assert z.is_file()
        origin=r0 if arm=="teacher_joint" else a
        run=from_rows(origin,groups[arm],deployment_id(ds,s,role,version,arm),
                     f"steel2_{ds}_{version}_{arm}_s{s}_{role}",origin["sha256"])
        dump_records(z,run)
    print(C.stamp(),"predictions",ds,s,role,version,flush=True)

def file(ds,version,role,arm,s):
    if arm in SAVED and (arm!="student" or version=="flat"):return baseline(ds,arm,s,role)
    if arm=="flat":return paths(ds,"flat")[1]/role/f"s{s}/joint.json.gz"
    return paths(ds,version)[1]/role/f"s{s}/{arm}.json.gz"

def summarize(ds,version,role):
    d,store=paths(ds,version)
    ref=C.readgz(baseline(ds,"r0",42,role))
    sources,counts=ST.design(ref)
    curves={}; by_arm={};paths_used=[]
    for arm in (SAVED+NEW+(("flat",) if version=="rare" else ())):
        ids=ST.joint.FIVE if arm=="r0" and ds=="neu" else C.SEEDS
        outcomes=[];measures=[]
        for s in ids:
            p=file(ds,version,role,arm,s)
            paths_used.append(p)
            r=C.readgz(p)
            assert r["names"]==ref["names"] and ST.EF.identity(r)==ST.EF.identity(ref)
            assert r["seed"]==s and r["dataset"]==ds and r["iou_thresholds"]==ref["iou_thresholds"]
            if arm in NEW:assert r["sha256"]==deployment_id(ds,s,role,version,arm)
            a,b=ST.calculate(r,counts)
            outcomes.append(a);measures.append(b)
        curves[arm]=ST.stack(outcomes)
        by_arm[arm]=dict(seeds=ids,individual=measures,mean=ST.means(measures),
                         scores={k:y[:,0].tolist() for k,y in curves[arm].items()})
        print(ds,role,arm,[round(curves[arm][k][:,0].mean(),4) for k in ST.KEYS],flush=True)
    comparisons={}
    for k in curves:
        if k!="joint":comparisons["joint_minus_"+k]=ST.compare(curves["joint"],curves[k],sources)
    for a,b in [("student","r0"),("v1","r0"),("priority_only","student"),("teacher_joint","r0")]:
        comparisons[a+"_minus_"+b]=ST.compare(curves[a],curves[b],sources)
    reference=C.load(ST.EF.OUT/ds/f"effects_{role}.json")["contrasts"]["main_minus_base"]
    for key,g in comparisons["v1_minus_r0"].items():
        np.testing.assert_allclose([g["value"],*g["joint95"]],[reference[key]["value"],*reference[key]["joint95"]],rtol=0,atol=1.e-8)
    path=store/role/"curves.npz"
    C.save_np(path,**{k+"_"+key:v for k,z in curves.items() for key,v in z.items()})
    C.save(d/f"{role}.json",dict(dataset=ds,version=version,role=role,lock=C.sha(d/"lock.json"),
        sources=sources,readouts=by_arm,comparisons=comparisons,files=C.hashes([*paths_used,path])))
    return comparisons

def run(ds,version,verify):
    d,_=paths(ds,version)
    if not admitted(ds,version):
        C.save(d/"gate.json",dict(status="stop_train_only",source=C.sha(H.OUT/f"{ds}.json"),validation_used=False))
        print("stopped on training folds",ds,version,flush=True)
        return
    if verify:assert (d/"result.json").exists()
    import torch,cv2
    torch.set_num_threads(2);cv2.setNumThreads(1)
    budgets={key:ST.cost(ds,T.load(ds,key)) for key in T.TYPES}
    budgets["r0_adjusted"]=ST.cost(ds,T.load(ds),True)
    for role in ROLES:
        for s in C.SEEDS:candidate(ds,s,role,version,verify)
        comparisons=summarize(ds,version,role)
        if role=="best":decision=ST.decide(ds,version,comparisons,budgets["hit"])
    C.save(d/"result.json",dict(version=version,dataset=ds,precision="FP32",batch=8,primary="best",
        budgets=budgets,decision=decision,files=C.hashes([d/"lock.json",d/"best.json",d/"last.json",H.OUT/f"{ds}.json"])))
    print(ds,version,decision,flush=True)

if __name__=="__main__":
    C.guard()
    action,version=sys.argv[1:3]
    assert action in ("lock","run","verify")
    for ds in sys.argv[3:] or T.DS:
        if action=="lock":lock(ds,version)
        else:run(ds,version,action=="verify")
