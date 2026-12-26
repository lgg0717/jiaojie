"""Re-usable development evaluation. Only authorized local splits can appear here."""
from scripts.steel_v2 import common as C,statistics as ST,study as S,deploy_eval as A
from scripts.contour.source import dump_records
from scripts.metrics import common_errors
from pathlib import Path
from statistics import stdev
import sys, hashlib
import numpy as np,torch,cv2
BASE=("r0","student","unified")
ROLES=("best","last")
KEY="slender_without_dominant"
U=C.R/"steel_unified"

def init():
    C.guard();torch.set_num_threads(2);cv2.setNumThreads(1)
def ref(ds,role,arm,seed):
    if arm=="unified":
        return U/ds/role/f"s{seed}/unified.json.gz"
    assert arm in BASE
    return S.baseline(ds,arm,seed,role)
def ids(ds,arm):
    assert ds in C.NAMES
    return ST.joint.FIVE if ds=="neu" and arm=="r0" else C.SEEDS
def reference_curves(ds,role,arm):
    assert arm in BASE
    folder=(U/ds if arm=="unified" else S.paths(ds,"flat")[1])
    p=folder/role/"curves.npz"
    index=C.load(C.ROOT/f"reports/steel_unified/{ds}/{role}.json")["files"]
    assert C.sha(p)==index[p.relative_to(C.ROOT).as_posix()]
    return p
def deps(ds):
    files=[Path(__file__),Path(S.__file__),Path(ST.__file__),Path(A.__file__),Path(A.V.__file__),
           Path(A.I.__file__),Path(ST.EF.__file__),Path(ST.joint.__file__),
           *[C.ROOT/f"scripts/{p}.py" for p in ("metrics","bootstrap","contour/metrics","contour/source")],
           C.ROOT/f"configs/{ds}.yaml",C.ROOT/"reports/support.json",
           C.ROOT/"reports/protocol/R0五种子比较预设.md"]
    for role in ROLES:
        files.extend(reference_curves(ds,role,arm) for arm in BASE)
        files.append(C.ROOT/f"reports/steel_unified/{ds}/{role}.json")
        for arm in BASE:
            for seed in ids(ds,arm):
                files.append(ref(ds,role,arm,seed))
        for s in C.SEEDS:
            a=S.check_reference(ds,s,role)
            assert a["names"]==C.NAMES[ds]
            files.extend([A.P.checkpoint(ds,s,"flat",role)/f"weights/{role}.pt",S.origin_folder(ds,s)/role/"audit.json"])
    return files

def save(path,lock,origin,rows,name,sha=None):
    code=hashlib.sha256((C.sha(lock)+path.relative_to(C.ROOT).as_posix()).encode()).hexdigest()
    dst=S.from_rows(origin,rows,code,name,sha or origin["sha256"])
    dst["arguments"]=dict(dst["arguments"],data=str(C.ROOT/"configs"/(origin["dataset"]+".yaml")),
        model="local_"+name)
    path.parent.mkdir(exist_ok=True,parents=True)
    dump_records(path,dst)
    return dst
def target(root,ds,role,s,arm):
    return root/ds/role/f"s{s}"/(arm+".json.gz")

def summary(out,root,lock,ds,role,arms,focus="full"):
    assert focus in arms and set(arms).isdisjoint(BASE)
    reference=C.readgz(ref(ds,role,"r0",42))
    identity=ST.EF.identity(reference)
    sources,counts=ST.design(reference)
    numbers={};series={};files=[lock];pair={}
    for arm in BASE+tuple(arms):
        vs=[];measures=[];errors=[];native=[]
        for seed in ids(ds,arm):
            path=ref(ds,role,arm,seed) if arm in BASE else target(root,ds,role,seed,arm)
            r=C.readgz(path); files.append(path)
            assert r["dataset"]==ds and r["seed"]==seed and r["names"]==C.NAMES[ds]
            assert ST.EF.identity(r)==identity and r["iou_thresholds"]==reference["iou_thresholds"]
            if arm not in BASE:
                assert r["sha256"]==hashlib.sha256((C.sha(lock)+path.relative_to(C.ROOT).as_posix()).encode()).hexdigest()
            v,m=ST.calculate(r,counts)
            vs.append(v);measures.append(m)
            native.append(100*float(np.mean(r["native_ap"])))
            if arm==focus:
                errors.append(dict(seed=seed,vs_student=common_errors(C.readgz(ref(ds,role,"student",seed)),r),
                                   vs_r0_same_id=common_errors(C.readgz(ref(ds,role,"r0",seed)),r)))
        data=series[arm]=ST.stack(vs)
        if arm in BASE:
            with np.load(reference_curves(ds,role,arm),allow_pickle=False) as z:
                for key in ST.KEYS:np.testing.assert_allclose(data[key],z[arm+"_"+key],rtol=0,atol=1e-10,equal_nan=True)
        if errors:pair[arm]=errors
        item=numbers[arm]=dict(seeds=ids(ds,arm),individual=measures,mean=ST.means(measures),
                            scores={k:x[:,0] for k,x in data.items()},native_ap=native)
        for k,g,field in (("slender","slender","weighted_ap"),("all","all","macro_ap"),(KEY,"slender","without_dominant")):
            assert abs(data[k][:,0].mean()-item["mean"]["groups"][g][field])<1.e-8
        print(ds,role,arm,[round(data[k][:,0].mean(),4) for k in ST.KEYS],flush=True)
    cm={k:ST.compare(series[focus],a,sources) for k,a in series.items() if k!=focus}
    path=root/ds/role/"curves.npz"
    C.save_np(path,**{arm+"_"+k:v for arm in series for k,v in series[arm].items()})
    C.save(out/ds/(role+".json"),dict(development=True,dataset=ds,role=role,batch=8,fp32=True,
        sources=sources,reads=numbers,paired_geometry=pair,comparisons=cm,focus=focus,
        files=C.hashes(files+[path]),lock=C.sha(lock)))
    return cm

def decision(ds,cm,cost,off="student"):
    ref=cm["r0"];control=cm[off];u=cm["unified"]
    sd=ref["slender"]["reference_sd"]
    primary=dict(slender=ref["slender"]["value"]>=sd,lower=ref["slender"]["joint95"][0]>0,
            overall=ref["all"]["value"]>=0,parameters=cost["reduction"][0]>=25,
            operations=cost["reduction"][1]>=25)
    if ds=="gc10":primary.update(non_weld=ref[KEY]["value"]>0)
    independent=dict(slender=control["slender"]["value"]>=sd,
                     lower=control["slender"]["joint95"][0]>0,overall=control["all"]["value"]>=-.5)
    similar=u["slender"]["value"]>=0 or u["slender"]["joint95"][0]<=0<=u["slender"]["joint95"][1]
    return dict(primary=primary,independent=independent,accepted=all(primary.values()) and all(independent.values()),
        r0_sd=sd,vs_u1_descriptive=similar,all_risk=ref["all"]["joint95"][0]<0,
        residual_uncertain=ref[KEY]["joint95"][0]<=0)
