"""Crossed source / independent seed uncertainty and operating-point summaries for V2."""
from scripts.steel_v2 import common as C
from scripts import metrics as M
from scripts.bootstrap import bootstrap_counts,N_BOOT
from scripts.sensitivity import joint
from scripts.contour_compare import effects as EF
import numpy as np
from statistics import stdev

KEYS=("slender","all","slender_without_dominant","all_without_dominant","other")
GROUPS=("all","slender","other")
def design(r):
    names=sorted({a["source"] for a in r["frames"]})
    leave=np.not_equal.outer(names,[a["source"] for a in r["frames"]]).astype(np.float64)
    counts=np.concatenate([bootstrap_counts(r),leave])
    return names,counts

def rates(r,group,thresh=.25):
    gt,ids,cls,score,hits=M.pool(r,group)
    not_main=cls!=len(r["names"])-1
    output={}
    for j in (0,5):
        for residual in (False,True):
            count=int(gt[:,:-1].sum() if residual else gt.sum())
            mask=(hits[:,j]!=-2)
            if residual:mask &= not_main
            pos=(hits[:,j]>=0)[mask]
            pick=(score[mask]>=thresh)
            tp=int((pick&pos).sum())
            fp=int(pick.sum()-tp)
            recall=100*tp/max(1,count)
            fpi=fp/len(gt)
            p=100*tp/max(1,tp+fp)
            # Scan only the ends of tied score blocks. Never give the detector an oracle tie break.
            conf=score[mask]
            ends=np.r_[conf[1:]!=conf[:-1],True] if len(conf) else np.zeros(0,bool)
            t=np.cumsum(pos)[ends];false=np.cumsum(~pos)[ends]
            at={str(b):float(100*t[false<=b*len(gt)].max(initial=0)/max(1,count)) for b in (.1,.25,.5,1.)}
            key=group+("_without_dominant" if residual else "")+f"_{50+j*5}"
            output[key]=dict(tp=tp,fp=fp,fn=count-tp,truth=count,precision=p,recall=recall,fp_per_image=fpi,
                             recall_at_fpi=at)
    return output

def calculate(r,counts):
    series={};groups={};points={}
    for g in GROUPS:
        series.update(EF.calculate(r,g,counts)[0])
        groups[g]=M.group_metrics(r,g)[0]
        if g in ("slender","all"):points.update(rates(r,g))
    for g in ("horizontal","vertical"):groups[g]=M.group_metrics(r,g)[0]
    assert set(series)==set(KEYS)
    if r["dataset"]=="gc10":
        unseen=set(C.load(C.ROOT/"reports/support.json")["gc10"]["val_unseen_sources"])
        frames=[f for f in r["frames"] if f["name"] in unseen]
        assert len(frames)==len({f["source"] for f in frames})==20
        groups["unseen_all"]=M.group_metrics(r,"all",frames)[0]
        groups["unseen_slender"]=M.group_metrics(r,"slender",frames)[0]
    return series,dict(groups=groups,operating=points)

def compare(left,right,sources):
    n_boot=N_BOOT+1
    primary=joint.compare(np.stack([left[k][:,:n_boot] for k in joint.KEYS],axis=2),
                          np.stack([right[k][:,:n_boot] for k in joint.KEYS],axis=2))
    result={}
    for k in KEYS:
        a,b=left[k],right[k]
        z=EF.summary(a,b,sources)
        assert z["valid_draws"]>.99*N_BOOT
        source=(a[:,1:n_boot].mean(0)-b[:,1:n_boot].mean(0))
        seed=a[joint.seed_draws(len(a),1),0].mean(1)-b[joint.seed_draws(len(b),0),0].mean(1)
        result[k]=dict(candidate=z["candidate"],reference=z["reference"],value=z["value"],joint95=z["joint95"],
             source95=joint.range95(source),seed95=joint.range95(seed),valid_draws=z["valid_draws"],
             scores=a[:,0].tolist(),reference_scores=b[:,0].tolist(),sample_sd=stdev(a[:,0].tolist()),
             reference_sd=stdev(b[:,0].tolist()),drop_source_range=[z["lowest"],z["highest"]],
             lowest_omission=z["lowest_omission"],highest_omission=z["highest_omission"],
             drop_seed=[np.delete(a[:,0],i).mean()-b[:,0].mean() for i in range(len(a))],
             drop_reference_seed=[a[:,0].mean()-np.delete(b[:,0],i).mean() for i in range(len(b))])
        if k in primary:
            t=primary[k]
            np.testing.assert_allclose([z["value"],*z["joint95"]],[t["value"],*t["joint95"]],rtol=0,atol=1.e-9)
    return result

def stack(samples):
    return {k:np.stack([x[k] for x in samples]) for k in KEYS}

def means(readings):
    def avg(a):return float(np.mean(a))
    first=readings[0]
    pt={}
    for k,row in first["operating"].items():
        pt[k]={f:avg([a["operating"][k][f] for a in readings]) for f in row if f!="recall_at_fpi"}
        pt[k]["recall_at_fpi"]={level:avg([a["operating"][k]["recall_at_fpi"][level] for a in readings]) for level in row["recall_at_fpi"]}
    groups={}
    for k,z in first["groups"].items():
        item={"n":z["n"]}
        for name,val in z.items():
            if name.endswith(("ap","ap50","ap75","dominant","r50")) and val is not None:
                item[name]=100*avg([a["groups"][k][name] for a in readings])
        item["classes"]={name:dict(n=g["n"],ap=None if g["ap"] is None else
              100*avg([r["groups"][k]["classes"][name]["ap"] for r in readings])) for name,g in z["classes"].items()}
        groups[k]=item
    return dict(groups=groups,operating=pt)

def cost(ds,trees,full=False):
    from models.contour import forest
    leaf={k:forest.validate(forest.read(trees,k)) for k in ("box","score")}
    # Max 300 outputs and 24 refined proposals. Shared NMS is excluded on both sides.
    param=sum(z["constants"] for z in leaf.values())+64
    ops=dict(clip_odds_sort=300*512,context_pairs=24*24*152,geometry=24*4096,
             trees=sum(24*m*(leaf[k]["trees"]*(10*leaf[k]["depth"]+3)+2500) for k,m in (("box",4),("score",1))))
    base=C.BASE[ds];deployed=base if full else C.COMPACT[ds]
    total=[deployed[0]+param,deployed[1]+sum(ops.values())]
    return dict(base=base,detector=deployed,trees=leaf,readout_constants=param,operations=ops,total=total,
                reduction=[100*(1-a/b) for a,b in zip(total,base,strict=True)])

def decide(ds,version,comparisons,budget):
    key="slender_without_dominant"
    main=comparisons["joint_minus_r0"]
    marker=comparisons["joint_minus_v1"]
    tests=dict(slender=main["slender"]["value"]>=main["slender"]["reference_sd"],
        positive_joint=main["slender"]["joint95"][0]>0,overall=main["all"]["value"]>=0,
        weights=budget["reduction"][0]>=25,operations=budget["reduction"][1]>=25)
    if ds=="gc10":
        tests.update(no_weld_vs_r0=main[key]["value"]>0,no_weld_vs_v1=marker[key]["value"]>0)
        if version=="rare":tests["vs_regular"]=comparisons["joint_minus_flat"][key]["value"]>0
    accepted=all(tests.values())
    return dict(tests=tests,accepted=accepted,
        residual_interval_above_zero=dict(vs_r0=main[key]["joint95"][0]>0,vs_v1=marker[key]["joint95"][0]>0),
        status="supported_on_development" if accepted else "failed_development_criterion")
