"""Shared AP, class-wise readouts and independent-seed, common-source uncertainty."""
from .evaluate import *
from statistics import stdev
from scripts.steel_v3.revision.statistics import draw
from scripts.bootstrap import N_BOOT


def calculate(d,role):
    assert d in DATASETS and role in R.ROLES
    ref=archive(d,role,"R0",42)
    identity=ST.EF.identity(ref)
    sources,counts=ST.design(ref)
    out=OUT/d/role
    work=WORK/"statistics"/d/role
    assert N_BOOT==5000 and len(sources)==(144 if d=="neu" else 127)
    summary,raw,byclass,contrasts,drift=[],[],[],[],[]
    series={}
    deps=[LOCK,Path(__file__),Path(ST.__file__),Path(ST.EF.__file__),Path(ST.joint.__file__),
          Path(M.__file__),Path(B.__file__),ROOT/"scripts/steel_v3/revision/statistics.py"]
    for arm in ARMS:
        xs=[]
        group=[]
        for seed in seeds(d,arm):
            r=read(d,role,arm,seed)
            p=path(d,role,arm,seed)
            m=p.with_suffix(".check")
            meta=C.load(m)
            deps.extend([p,m])
            assert ST.EF.identity(r)==identity and r["iou_thresholds"]==ref["iou_thresholds"]
            info=dict(ds=d,role=role,arm=arm,seed=seed)
            scores=measure(r)
            assert scores==meta["scores"]
            raw.append(dict(**info,**scores))
            group.append(scores)
            for field,value in meta["archive_delta"].items():
                drift.append(dict(**info,metric=field,delta=value))
            for key in ("all","slender","other"):
                for c,stats in M.group_metrics(r,key)[0]["classes"].items():
                    byclass.append(dict(**info,group=key,category=c,gt=stats["n"],
                        **{k:100*v if v is not None else "" for k,v in stats.items() if k!="n"}))
            arr=work/f"{arm}_{seed}.npz"
            rec=arr.with_suffix(".json")
            if rec.exists():
                log=C.load(rec)
                C.check(log["files"])
                assert log["job"]==[d,role,arm,seed]
                with np.load(arr,allow_pickle=False) as data:
                    curves={k:data[k] for k in ST.KEYS}
            else:
                curves,_=ST.calculate(r,counts)
                C.save_np(arr,**curves)
                C.save(rec,dict(job=[d,role,arm,seed],files=C.hashes([arr,m,p,Path(__file__),Path(ST.__file__)])))
            for k in ("all","slender","slender_without_dominant","other"):
                assert abs(curves[k][0]-scores[k])<1e-8
            xs.append(curves)
            deps.extend([arr,rec])
        series[arm]=ST.stack(xs)
        cols={k:[z[k] for z in group] for k in group[0]}
        summary.append(dict(ds=d,role=role,arm=arm,n=len(group),**{k:float(np.mean(v)) for k,v in cols.items()},
                            **{k+"_sd":stdev(v) for k,v in cols.items()}))
        print(C.stamp(),d,role,arm,summary[-1]["slender"],flush=True)
    for arm in ARMS:
        if arm=="D3":
            continue
        cm=ST.compare(series["D3"],series[arm],sources)
        for k in ST.KEYS:
            rec=cm[k]
            draws=draw(series["D3"][k],series[arm][k])
            np.testing.assert_allclose(rec["joint95"],np.nanquantile(draws,[.025,.975]),atol=1e-9,rtol=0)
            contrasts.append(dict(ds=d,role=role,left="D3",right=arm,metric=k,diff=rec["value"],
                low=rec["joint95"][0],high=rec["joint95"][1],valid=rec["valid_draws"],
                omit_seed_min=min(rec["drop_seed"]+rec["drop_reference_seed"]),
                omit_seed_max=max(rec["drop_seed"]+rec["drop_reference_seed"]),
                omit_source_min=rec["drop_source_range"][0],omit_source_max=rec["drop_source_range"][1]))
    for name,values in (("means",summary),("individual",raw),("by_class",byclass),("contrasts",contrasts),("archive_drift",drift)):
        f=out/(name+".csv")
        B.save_csv(f,values)
        deps.append(f)
    C.save(out/"verified.json",dict(data=d,role=role,identical_frame_truth=True,development=True,
           draws=N_BOOT,source_count=len(sources),counts=len(raw),files=C.hashes(deps)))


if __name__=="__main__":
    check()
    for ds in sys.argv[1:] or DATASETS:
        for role in R.ROLES:
            calculate(ds,role)
