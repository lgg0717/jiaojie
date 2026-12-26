"""Study the loss of geometric information when deploying the same full-width network as low-rank operators.

No optimization or validation access. Rank and sensitivity information come solely from the training split.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import json
from scripts.subspace.sample import sample_set,read_images,collect,replay,totals,cv2,torch
from scripts.edge_init import pretrained
from scripts.train import write_json,ROOT,RUNS,timestamp,digest
from scripts.status import read_json
from models.subspace.operators import eligible,solve,allocation,change,apply,dense_equivalent
from thop import profile

REPORT=ROOT/"reports/subspace"
OUT=RUNS/"subspace"
BASE=dict(neu=(2591010,6504960000),gc10=(2591790,6509260800))
FILES=("scripts/subspace/sample.py","scripts/subspace/diagnose.py","models/subspace/operators.py",
       "scripts/edge_init.py","models/regression.py","scripts/support.py")


def profile_model(model):
    with torch.inference_mode():
        macs,_=profile(deepcopy(model).cpu().eval(),inputs=(torch.zeros(1,3,640,640),),verbose=False)
    return sum(p.numel() for p in model.parameters()),round(macs*2)


def factorizations(model,stats,ds,extra=51200):
    layers=eligible(model)
    sizes={k:v["hw"] for k,v in stats.items()}
    code={mode:{k:solve(b,stats[k],mode=="sides") for k,b in layers.items()} for mode in ("plane","sides")}
    # Same ranks for both transfer operators, determined once from the proposed distortion.
    ranks=allocation(layers,sizes,code["sides"],BASE[ds],extra)
    p,g=BASE[ds]
    results=[]
    for k,block in layers.items():
        r=ranks[k]
        saved=change(block,sizes[k],r)
        p-=saved[0]
        g-=saved[1]
        item=dict(name=k,cin=block.conv.in_channels,cout=block.conv.out_channels,
                  rank=r,hw=sizes[k],stride=int(block.conv.stride[0]),params_saved=saved[0],
                  flops_saved=saved[1],nonzero=bool(stats[k]["gram"].trace()>0))
        op=code["sides"][k]
        sg=torch.sqrt(block.bn.running_var.double()+block.bn.eps)
        for v in code:
            a,b=code[v][k].atoms(r)
            proj=(b@a)*sg[None,:]/sg[:,None]
            err=torch.eye(len(sg),dtype=torch.float64)-proj
            energy=err@op.cov@err.T
            item[v+"_energy"]=float(energy.trace()/op.cov.trace())
            item[v+"_metric"]=float((op.metric@energy).trace()/(op.metric@op.cov).trace())
            if v=="sides":
                assert abs(item[v+"_metric"]-op.remaining(r))<1.e-8
        assert item["plane_energy"]<=item["sides_energy"]+1e-8
        assert item["sides_metric"]<=item["plane_metric"]+1e-8
        results.append(item)
    subnets={v:apply(model,atoms,ranks) for v,atoms in code.items()}
    assert p<=BASE[ds][0]*.75 and g+extra<=BASE[ds][1]*.75
    assert profile_model(model)==BASE[ds]
    for tiny in subnets.values():
        assert profile_model(tiny)==(p,g),((p,g),profile_model(tiny))
    deploy=dict(params=p,gflops=(g+extra)/1.e9,saved_params=1-p/BASE[ds][0],saved_flops=1-(g+extra)/BASE[ds][1],
                unchanged=sum(u["rank"]==u["cout"] for u in results))
    return code,ranks,deploy,results,subnets


def inspect(ds,limit):
    old,path=pretrained(ds,42,"fullspan",torch.device("cpu"))
    fit,check=sample_set(ds)
    if limit:
        fit,check=fit[:limit],check[:limit]
    print(timestamp(),ds,"collecting",len(fit),"training images",flush=True)
    stats,obs=collect(old,fit,ds)
    print(timestamp(),ds,obs,"zero gradient layers",[k for k,v in stats.items() if v["gram"].trace()==0],flush=True)
    codes,ranks,budget,rows,versions=factorizations(old,stats,ds)
    print(timestamp(),ds,budget,list(ranks.values()),flush=True)
    pixels=next(read_images(ds,check,2))[0]
    with torch.inference_mode():
        dense=dense_equivalent(old,codes["sides"],ranks)
        small=versions["sides"]
        x,y=dense(pixels)[0],small(pixels)[0]
        gap=float(abs(x-y).max())
        assert gap<.06,gap
        fusion=deepcopy(small).eval().fuse(verbose=False)(pixels)[0]
        difference=float(abs(y-fusion).max())
        assert difference<.06,difference
    values=replay(old,versions,check,ds)
    summary=totals(values)
    result=dict(dataset=ds,seed=42,input=path.relative_to(ROOT).as_posix(),weight=digest(path),
                files={f:digest(ROOT/f) for f in FILES},statistics=obs,structure=budget,
                layers=rows,check=summary,rows=values,dense_gap=gap,fuse_gap=difference,
                fit_names=[f.name for f,_,_ in fit],check_names=[f.name for f,_,_ in check])
    folder=OUT if limit else REPORT
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/f"{ds}_diagnostic.json",result)
    print(timestamp(),ds,"check",summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=list(BASE)+["both"])
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    for ds in BASE if a.dataset=="both" else [a.dataset]:
        inspect(ds,8 if a.smoke else None)
