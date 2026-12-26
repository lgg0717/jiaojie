"""Formal frozen comparison and same-weight counterfactuals for the unified postprocessor."""
from scripts.steel_unified import train as T
from scripts.steel_unified.train import U,K,DS,C,RUN,OUT,Path,sys,np,torch
from scripts.steel_v2 import study as S,statistics as ST,deploy_eval as A
from scripts.contour import budget
from scripts.contour.source import dump_records
import hashlib,gc

LOCK=OUT/"study_lock.json"
ARMS=("unified","neutral","position","rank")
OLD=("r0","v1","student","joint")
def inputs():
    files=[Path(__file__),Path(ST.__file__),Path(S.__file__),Path(A.__file__),Path(A.V.__file__),Path(budget.__file__),
           Path(A.I.__file__),T.LOCK,OUT/"choice.json",C.ROOT/"scripts/contour/metrics.py",
           C.ROOT/"scripts/contour/source.py",C.ROOT/"scripts/contour_compare/effects.py",C.ROOT/"scripts/sensitivity/joint.py"]
    for d in DS:
        a,b=S.paths(d,"flat")
        assert S.admitted(d,"flat")
        for role in S.ROLES:
            p=a/(role+".json")
            C.check(C.load(p)["files"])
            files.extend([p,b/role/"curves.npz"])
            for s in C.SEEDS:
                f=A.P.folder(d,s,"flat",role)
                files.extend([f/"manifest.json",f/"detector.npz"])
        for s in C.SEEDS:
            p=T.folder(d,s)
            z=C.load(p/"fit.json")
            C.check(z["files"])
            assert z["lock"]==C.sha(T.LOCK) and z["held"] is None
            files.extend([p/"fit.json",p/"trees.npz"])
    return {**T.inputs(),**C.hashes(files)}
def permit():
    assert C.load(T.LOCK)["files"]==T.inputs()
    c=T.select()
    assert c and C.load(LOCK)["config"]==c
    C.check(C.load(LOCK)["files"])
    return c
def attach(d,s):
    net=T.get(d,s)
    with np.load(T.folder(d,s)/"trees.npz",allow_pickle=False) as m:t=dict(m)
    a=budget.extra(net,t,photo=True,geometry=False)
    for q in ("raw_top_score_and_selection","top_side_softmax_and_gather"):del a["segments"][q]
    a["segments"].update(post_nms_pairs=24*24*160,measurements=24*8192,priority=300*512)
    a["ops"]=sum(a["segments"].values())
    a["parameters"]+=256
    return net,t,budget.validate(a,C.COMPACT[d],C.BASE[d])
def thumb(x,win):
    l,t,r,b=win
    return torch.nn.functional.interpolate(x[:,0:1,t:b,l:r],size=(200,200),mode="bilinear",align_corners=False)[:,0].mul(255.).round().byte()
def path(d,role,s,arm):
    return RUN/d/role/f"s{s}"/(arm+".json.gz")
def dump(p,origin,z):
    p.parent.mkdir(parents=True,exist_ok=True)
    code=hashlib.sha256((C.sha(LOCK)+p.relative_to(RUN).as_posix()).encode()).hexdigest()
    result=S.from_rows(origin,z,code,p.stem,origin["sha256"])
    dump_records(p,result)
    return result

@torch.inference_mode()
def generate(d,role,s,config):
    ref=S.check_reference(d,s,role)
    expected=S.as_rows(ref)
    m=A.V.Detector(A.P.folder(d,s,"flat",role),"cuda:0",graph=False,use_native=False)
    assert m.meta["source"]==ref["sha256"]
    net,trees,cost=attach(d,s)
    a={k:[] for k in ARMS}; kernel=K.Kernel()
    for j in range(0,len(expected),8):
        x=A.V.tensor([A.get(d,r["name"]) for r in ref["frames"][j:j+8]],d,"cuda:0")
        b=A.V.reference(m.compute(x))
        A.exact(b,expected[j:j+8])
        im=thumb(x,m.window).cpu().numpy()
        z=U.update(b,m.window,im,net,trees,kernel)
        q=U.arms(b,m.window,z,**config)
        for k in ARMS:a[k].extend(q[k])
        if j==0:
            u=U.update(b,m.window,im,net,trees,None)
            A.exact(q["unified"],U.arms(b,m.window,u,**config)["unified"])
    for k in ARMS:dump(path(d,role,s,k),ref,a[k])
    print(C.stamp(),d,role,s,"verified",len(expected),"detector frames",flush=True)
    return cost

def curves(fp,k):
    with np.load(fp,allow_pickle=False) as src:return {n:src[k+"_"+n] for n in ST.KEYS}
def measure(d,files):
    reference=C.readgz(S.baseline(d,"r0",42,"best"))
    names,counts=ST.design(reference)
    v=[];measures=[]
    for s,p in zip(C.SEEDS,files,strict=True):
        r=C.readgz(p)
        assert r["dataset"]==d and r["seed"]==s and ST.EF.identity(r)==ST.EF.identity(reference)
        a,b=ST.calculate(r,counts)
        v.append(a);measures.append(b)
    data=ST.stack(v)
    item=dict(mean=ST.means(measures),individual=measures,scores={k:x[:,0] for k,x in data.items()})
    for k,group,met in (("all","all","macro_ap"),("slender","slender","weighted_ap"),
                        ("slender_without_dominant","slender","without_dominant")):
        assert abs(data[k][:,0].mean()-item["mean"]["groups"][group][met])<1e-8
    return names,data,item
def decide(d,cm,cost):
    return ST.decide(d,"flat",{"joint_minus_"+k:v for k,v in cm.items()},cost)
def evaluate(d,role,gen=False):
    config=permit()
    if d=="gc10":
        gate=C.load(OUT/"neu/best.json")
        assert gate["decision"]["accepted"] and gate["lock"]==C.sha(LOCK)
    cost=[]
    for s in C.SEEDS:
        c=generate(d,role,s,config) if gen else attach(d,s)[2]
        cost.append(c)
        gc.collect()
    worst=dict(reduction=np.min([a["reduction"] for a in cost],0))
    old=S.paths(d,"flat")[1]/role/"curves.npz"
    values={k:curves(old,k) for k in OLD}
    results={};files=[old,LOCK]
    for arm in ARMS:
        ps=[path(d,role,s,arm) for s in C.SEEDS]
        names,values[arm],results[arm]=measure(d,ps);files.extend(ps)
        print(C.stamp(),d,role,arm,[round(values[arm][k][:,0].mean(),3) for k in ST.KEYS],flush=True)
    cm={k:ST.compare(values["unified"],v,names) for k,v in values.items() if k!="unified"}
    decision=decide(d,cm,worst)
    p=RUN/d/role/"curves.npz"
    C.save_np(p,**{arm+"_"+k:v for arm in ARMS for k,v in values[arm].items()})
    doc=dict(lock=C.sha(LOCK),files=C.hashes(files+[p]),readouts=results,comparisons=cm,decision=decision,
             dataset=d,role=role,batch=8,fp32=True,cost=cost,worst=worst,configuration=config,development=True)
    C.save(OUT/d/(role+".json"),doc)
    print(d,role,decision,flush=True)
    return decision["accepted"]
if __name__=="__main__":
    T.init()
    task=sys.argv[1]
    if task=="lock":
        c=T.select()
        assert c
        C.lock(LOCK,[C.ROOT/q for q in inputs()],config=c,arms=ARMS,controls=OLD,roles=S.ROLES,seeds=C.SEEDS,replicates=5000)
    else:
        assert task in ("run","verify","replay")
        for ds in sys.argv[2:] or DS:
            if ds=="gc10" and not C.load(OUT/"neu/best.json")["decision"]["accepted"]:break
            for role in S.ROLES:
                if task!="run":assert (OUT/ds/(role+".json")).exists()
                evaluate(ds,role,task!="verify")
