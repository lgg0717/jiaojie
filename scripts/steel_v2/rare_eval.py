"""Cross-fitted, coil-disjoint comparison of the extra positive costs. No validation data."""
from scripts.steel_v2 import common as C, fit as F, confirm as H, rare_train as T
from scripts.contour_nested import score
from scripts.contour_gc import candidates
from models.steel_v2 import runtime as V
from pathlib import Path
from ultralytics.nn.tasks import load_checkpoint
import numpy as np, sys, torch, cv2

DS="gc10"
OUT=T.OUT
STORE=C.RUN/"rare"
LOCK=OUT/"outer_lock.json"
RESULT=OUT/"screen.json"
PERMIT=OUT/"formal_lock.json"
REF=H.OUT/(DS+".json")
KEY="slender_without_dominant"
CONTROLS=("teacher","student","joint")

def inputs():
    m=C.load(REF)
    assert m["only_train"] and m["lock"]==C.sha(H.LOCK)
    C.check(m["files"])
    deps=[Path(__file__),Path(V.__file__),Path(candidates.__file__),Path(score.__file__),Path(H.__file__),
          T.LOCK,REF,F.LOCK,H.LOCK,T.DOC,C.OUT/"二版比较预设.md",
          C.ROOT/".venv/Lib/site-packages/ultralytics/utils/nms.py",C.ROOT/"scripts/metrics.py"]
    for k in range(3):
        deps.extend(F.path(DS,k)/q for q in ("hit.npz","ordinary.npz","fit.json"))
        deps.append(T.T.receipt(DS,"student",k))
    return {**C.hashes(deps),**m["files"]}

def lock():
    assert not any(T.path("outer",k).exists() for k in range(3))
    T.verify()
    C.lock(LOCK,[C.ROOT/p for p in inputs()],only_train=True,threshold_points=.10,folds_minimum=2,
        require_positive_vs_teacher=[KEY,"slender","all"],estimator="pooled_three_folds_stratified_by_coil",
        seed_range=[912,913,914],batch=8,role="last",views=["original"])

def checked():
    settings=C.load(LOCK)
    assert settings["only_train"] and settings["files"]==inputs()
    assert len(score.GROUPS)==5 and T.verify()
    return settings

def load_arm(arm):
    path=H.STORAGE/DS/(arm+".npz")
    with np.load(path,allow_pickle=False) as arr:
        rows=np.split(arr["rows"],arr["lengths"].cumsum()[:-1])
        return dict(zip(arr["names"].tolist(),rows,strict=True)),{q:arr[q] for q in arr if q not in ("names","rows","lengths")}

@torch.inference_mode()
def capture(k,images,table):
    audit=OUT/f"outer{k}.json"
    info=C.load(audit)
    C.check(info["files"])
    assert info["lock"]==C.sha(T.LOCK)
    r=T.inspect("outer",k)
    folder=T.path("outer",k)
    weights=folder/"weights/last.pt"
    members=C.load(folder/"membership.json")
    assert members==T.P.membership(k)
    assert all(a==60 for a in info["same_inputs"]),info["same_inputs"]
    names=members["held"]
    assert names==sorted(n for n,z in table.items() if z["fold"]==k)
    assert not {table[n]["coil"] for n in names}.intersection(table[n]["coil"] for n in members["train"])
    net,c=load_checkpoint(weights,device="cuda:0",fuse=True)
    assert c["training_only"] and c["epoch"]==59 and c["nesting"]==(DS,"student",k)
    assert r["last_sha256"]==C.sha(weights) and r["spec"]["seed"]==912+k
    assert net.model[-1].nc==10 and net.model[-1].dfl.mode=="span"
    net.float().eval().requires_grad_(False)
    banks={tag:F.load(DS,tag,k) for tag in F.TYPES}
    assert C.load(F.path(DS,k)/"fit.json")["excludes"]==k
    raw=[];joint=[]
    for j in range(0,len(names),8):
        x=candidates.train_image(images,[table[n]["index"] for n in names[j:j+8]])
        rows=V.reference(net(x)[0])
        raw.extend(rows)
        joint.extend(H.predict(DS,rows,banks)["joint"])
    return names,{"rare":raw,"rare_joint":joint},[weights,audit,folder/"record.json",folder/"membership.json"]

def analyze(verify):
    spec=checked()
    if verify:assert RESULT.exists()
    table=T.P.table(True)
    images=T.P.training_pixels()
    flat=C.load(REF)
    names,weights,sizes=score.samples(DS)
    assert sizes==flat["counts"] and len(names)==1840
    refrows={};curves={}
    for arm in CONTROLS:refrows[arm],curves[arm]=load_arm(arm)
    pooled={};folds=[];files=[];rows={"rare":[],"rare_joint":[]};labels=[]
    for k in range(3):
        n,pred,used=capture(k,images,table)
        files.extend(used)
        y=C.labels(DS,n)
        labels.extend(y)
        for a in rows:rows[a].extend(pred[a])
        for a in CONTROLS:pred[a]=[refrows[a][i] for i in n]
        values={a:score.evaluate(C.record(DS,y,v))[0]["score"] for a,v in pred.items()}
        for a in CONTROLS:
            assert values[a]==flat["folds"][k][a]
        folds.append(values)
        print(k,{a:round(v[KEY],4) for a,v in values.items()},flush=True)
    assert sorted(i["name"] for i in labels)==names
    for arm,data in rows.items():
        r=C.record(DS,labels,data)
        pooled[arm],curves[arm]=score.evaluate(r,weights)
        out=STORE/(arm+".npz")
        C.save_np(out,names=np.asarray([f["name"] for f in labels]),rows=np.concatenate(data),
                  lengths=np.asarray(list(map(len,data)),np.int32),**curves[arm])
        files.append(out)
        print(arm,pooled[arm]["score"],flush=True)
    comps={a+"_minus_"+b:score.difference(curves[a],curves[b]) for a in rows
           for b in (*CONTROLS,"rare") if a!=b}
    versus=[z["rare_joint"][KEY]-z["joint"][KEY] for z in folds]
    d=comps["rare_joint_minus_teacher"]
    tests={q+"_vs_teacher":d[q]["delta"]>0 for q in spec["require_positive_vs_teacher"]}
    tests["above_margin"]=comps["rare_joint_minus_joint"][KEY]["delta"]>spec["threshold_points"]
    tests["fold_majority"]=sum(x>0 for x in versus)>=spec["folds_minimum"]
    passed=all(tests.values())
    ok=passed and bool(flat["continue_joint"])
    C.save(RESULT,dict(only_train=True,lock=C.sha(LOCK),files=C.hashes(files),folds=folds,pooled=pooled,
        seed_estimate=False,comparisons=comps,fold_gains=versus,tests=tests,passed=passed,flat_gate=flat["continue_joint"],
        decision="eligible" if ok else "stop_train_only"))
    if ok:
        if not PERMIT.exists():
            assert not verify and all(not T.path("formal",s).exists() for s in C.SEEDS)
            C.lock(PERMIT,[LOCK,T.LOCK,RESULT,REF,T.DOC,C.OUT/"二版比较预设.md",Path(__file__),*files],
                   authorized_by_train_screen=True,seeds=C.SEEDS,selection="all_class_map",epochs=60)
        C.check(C.load(PERMIT)["files"])
    else:assert not PERMIT.exists()
    print("rare eligible",ok,tests,versus,flush=True)

if __name__=="__main__":
    C.guard()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    action=sys.argv[1]
    if action=="lock":lock()
    else:
        assert action in ("run","verify")
        analyze(action=="verify")
