"""Verify compact weights, paired differences, frozen initialization and all frozen metrics."""
import argparse
from pathlib import Path
from datetime import datetime
import json
import numpy as np
from scripts.cosection.gate import (ROOT,RUNS,REPORT,LOCK,digest,read_json,history,METRIC,PASSES,
                                   identity,bank,now,verify_lock,reference,yaml)
from scripts.cosection.prepare import load_initial,state_hash
from scripts.subspace.diagnose import BASE,profile_model
from scripts.cosection.prepare import restored,verify_model
from scripts.rim.verify_events import inspect
from scripts.audit_checkpoints import probe
from models.cosection.detail import EXTRA_COST
from scripts.train import write_json,torch
from scripts.trace_train import TRACE_EPOCHS,COLUMNS
from scripts.metrics import load_run,summarize
from ultralytics.nn.tasks import load_checkpoint


@torch.inference_mode()
def checkpoint(name,role,record,meta):
    ds,v,s=identity(name)
    nc=dict(neu=6,gc10=10)[ds]
    path=RUNS/name/"weights"/f"{role}.pt"
    code=digest(path)
    assert code==record[role+"_sha256"]
    net=load_checkpoint(path,device=torch.device("cpu"),fuse=False)[0].float().eval()
    spec=record["spec"]
    assert net.yaml["steel_architecture"]==spec["architecture"]
    assert getattr(net,"criterion",None) is None and all(not hasattr(m,"teacher") for m in net.modules())
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in net.modules())
    names=yaml.safe_load((ROOT/f"configs/{ds}.yaml").read_text("utf-8-sig"))["names"]
    assert net.names==(dict(enumerate(names)) if isinstance(names,list) else names)
    assert verify_model(net,nc,meta["compact"])==meta["parameters"]
    head=net.model[-1]
    assert getattr(head.dfl,"mode","base")==spec["loss"]
    err=probe(head,spec["loss"])
    assert all(torch.isfinite(x).all() for x in net.state_dict().values())
    p,ops=profile_model(net)
    ops+=51200*int(spec["loss"]=="span")+int(v!="off")*EXTRA_COST
    assert p==meta["parameters"] and ops==meta["ops"]
    boot=(1,3,672,672) if ds=="neu" else (1,3,352,672)
    x=torch.rand(boot,generator=torch.Generator().manual_seed(1983))
    a=net(x)[0]
    assert tuple(a.shape)==(1,nc+4,sum((boot[-1]//k)*(boot[-2]//k) for k in (8,16,32)))
    assert a.isfinite().all()
    b=net.fuse(verbose=False)(x)[0]
    assert net.is_fused() and b.isfinite().all()
    diff=float(abs(a-b).max())
    assert diff<.08,diff
    return dict(sha256=code,parameters=p,ops=ops,decoder=type(head.dfl).__name__,projection_error=err,
                inference_shape=list(boot),max_fused_difference=diff,source_layers=list(head.f),
                budget=(4*p<=3*BASE[ds][0] and 4*ops<=3*BASE[ds][1]))


def examine(name,verify=False):
    torch.set_num_threads(2)
    lock=verify_lock()
    ds,v,s=identity(name)
    init,meta=load_initial(name)
    arm=lock["spec"]["versions"][v]
    path=RUNS/name
    record=read_json(path/"record.json")
    spec=record["spec"]
    assert record["status"]=="completed" and record["epochs"]==60
    assert spec["cosection_lock"]==digest(LOCK) and meta["lock"]==lock["previous"]
    assert spec["code_and_config"]==lock["files"]
    assert spec["parent"]==reference(ds,arm["parent"],s)
    assert spec["loss"]==arm["loss"] and spec["compression"]==arm["compression"]
    assert (spec["dataset"],spec["seed"])==(ds,s)
    assert spec["pretrained"]==meta["file_sha256"] and spec["initialization"]==digest(bank(name)/"summary.json")
    lineage=read_json(RUNS/spec["parent"]/"record.json")
    assert spec["parent_best"]==lineage["best_sha256"]==meta["parent_sha256"]
    assert spec["splits"]==lineage["spec"]["splits"] and lineage["epochs"]==100
    assert datetime.fromisoformat(meta["started"])<=datetime.fromisoformat(lock["time"])<=datetime.fromisoformat(record["started"])
    cfg=yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf-8-sig"))
    cfg.update(yaml.safe_load((ROOT/"configs/transfer.yaml").read_text("utf-8-sig")))
    assert spec["recipe"]==cfg
    transfer=read_json(path/"transfer.json")
    rebuilt,_,_=restored(name,dict(neu=6,gc10=10)[ds])
    assert transfer['base_hash']==meta['base_hash'] and transfer['detail_ops']==digest(ROOT/'models/cosection/detail.py')
    assert transfer['design']==v and transfer['compression']==arm['compression']
    assert state_hash(rebuilt)==transfer["initial_state_sha256"]==meta["initial_state_sha256"]
    assert transfer["parameters"]==meta["parameters"] and transfer["ops"]==meta["ops"]
    weights={role:checkpoint(name,role,record,meta) for role in ("best","last")}
    assert weights["best"]["budget"]==weights["last"]["budget"]==True
    rows=history(path)
    assert [int(r["epoch"]) for r in rows]==list(range(1,61))
    best=max(rows,key=lambda r:(float(r[METRIC]),int(r["epoch"])))
    assert abs(float(best[METRIC])-record["best_fitness"])<1e-5
    baseline=load_run(reference(ds,"r0",s))
    data=load_run(name)
    metrics=read_json(path/"validation/metrics.json")
    assert json.loads(json.dumps(summarize(data),allow_nan=False))==metrics
    assert metrics["sha256"]==data["sha256"]==weights["best"]["sha256"]
    assert metrics["max_native_ap_error"]<1.e-7
    assert data["script_sha256"]==digest(ROOT/"scripts/evaluate.py")
    assert all(data["arguments"][k]==baseline["arguments"][k] for k in baseline["arguments"] if k!="model")
    assert data["names"]==baseline["names"] and data["iou_thresholds"]==baseline["iou_thresholds"]
    assert len(data["frames"])==len(baseline["frames"])==dict(neu=144,gc10=230)[ds]
    for x,y in zip(data["frames"],baseline["frames"],strict=True):
        assert all(x[k]==y[k] for k in ("name","source","size","shape","targets","truth"))
    assert metrics["input_shapes"]==([[672,672]] if ds=="neu" else [[352,672]])
    files=[init,bank(name)/"summary.json"]
    if meta["compact"]:
        files.append(bank(name)/"moments.npz")
    assert spec["objective"]==arm["objective"] and spec["readout"]=="uniform_epoch"
    import gzip
    with gzip.open(path/'last_validation/predictions.json.gz','rt',encoding='utf8')as f:last=json.load(f)
    assert last['sha256']==weights['last']['sha256'] and last['role']=='last' and last['epoch']==60
    assert last['script_sha256']==digest(ROOT/'scripts/sensitivity/readout.py')
    assert all(last['arguments'][k]==data['arguments'][k] for k in data['arguments'] if k!='model')
    assert json.loads(json.dumps(summarize(last),allow_nan=False))==read_json(path/'last_validation/metrics.json')
    assert all(x[k]==y[k] for x,y in zip(data['frames'],last['frames'],strict=True)for k in ('name','source','size','shape','targets','truth'))
    files.extend([path/'last_validation/predictions.json.gz',path/'last_validation/metrics.json'])
    detail=[]
    reports=[]
    files+=[path/p for p in ("weights/best.pt","weights/last.pt","transfer.json","record.json","results.csv",
                             "validation/metrics.json","validation/predictions.json.gz","args.yaml")]
    primary={f.name for f in (ROOT/f"data/{ds}/images/train").glob("*.jpg")}
    assert len(primary)==dict(neu=1296,gc10=1840)[ds]
    n=0
    for e in range(1,61):
        mark=path/f"coverage/epoch{e:03d}.json"
        a=read_json(mark)
        assert a["epoch"]==e and a["sample_count"]==len(primary)==len(a["sample_order"])
        assert set(a["sample_order"])==primary and a["training_targets"]>0
        n+=a["training_targets"]
        assert a["source"]==meta["parent_state"]
        reports.append(inspect(path,e,arm,a,files))
        with np.load(path/f"coverage/transfer{e:03d}.npz") as z:
            norms=[]
            for layer,c in ((17,64),(20,128)):
                a_extra=z['detail'+str(layer)].astype(float)
                assert a_extra.shape==(c,2*c)
                norms.extend([np.linalg.norm(sub)for sub in np.split(a_extra,2,axis=1)])
            assert min(norms)>0 and np.isfinite(norms).all()
            detail.append(norms)
        mate=read_json(RUNS/f"tv_{ds}_joint_s{s}"/"coverage"/mark.name)
        for key in ("sample_order","training_targets","original_labels"):
            assert a[key]==mate[key],(name,e,key)
        files.append(mark)
        if e in TRACE_EPOCHS:
            f=path/f"assignment/epoch{e:03d}.npz"
            with np.load(f,allow_pickle=False) as z:
                assert int(z["epoch"])==e and int(z["batches"])==len(primary)//16
                assert tuple(z["columns"])==COLUMNS and np.isfinite(z["rows"]).all()
            files.append(f)
    event={k:sum(a[k] for a in reports) for k in reports[0]}
    for field in ("mean_error","max_error"):
        event[field]=max(a[field] for a in reports)
    assert event["mean_steps"]>60 and event["mean_count"]>event["mean_steps"]
    assert event["cells"]>0 and event["thin"]>0 and event["patches"]==60
    assert event["added"]>0
    result=dict(detail_norm=detail,objective=arm["objective"],events=event,name=name,lock=digest(LOCK),weights=weights,epochs=len(rows),parent=spec["parent"],
                best_epoch=int(best["epoch"]),train_csv_s=float(rows[-1]["time"]),calibration_s=meta["extra"],prior_setup_s=meta["elapsed_s"],
                parameters=meta["parameters"],ops=meta["ops"],budget=weights["best"]["budget"],
                batches=len(primary)//16*60,actual_targets=n,primary_targets=n,frames=len(data["frames"]),
                predictions=sum(len(f["scores"]) for f in data["frames"]),files={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    dest=path/"cosection_audit.json"
    if dest.exists() or verify:
        stored=read_json(dest)
        # The absolute difference between two CPU arithmetic paths is measured, not bit-stable.
        # Retain both original observations. Re-check the pre-existing 0.08 bound on every invocation.
        for role in ("best","last"):
            a=stored["weights"][role].pop("max_fused_difference")
            b=result["weights"][role].pop("max_fused_difference")
            assert 0<=a<.08 and 0<=b<.08
        assert result==stored
    else:
        write_json(dest,result)
    print(now(),name,result["best_epoch"],result["parameters"],result["ops"],"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=PASSES)
    p.add_argument("--verify",action="store_true")
    opt=p.parse_args()
    examine(opt.name,opt.verify)
