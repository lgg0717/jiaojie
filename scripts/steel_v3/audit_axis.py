"""Recompute the locked axis screen on train-only holdouts without changing the first result."""
from scripts.steel_v2 import common as C
from scripts.steel_v3 import eval_outer as E
from scripts.contour_nested import score as S
from scripts.metrics import groups,common_errors
from scripts.crossfit import samples
from pathlib import Path
import sys
import torch
import numpy as np

D=C.ROOT/"reports/steel_v3"
R=C.R/"steel_v3/replay"
LOCK=D/"neu_train_lock_v2.json"

def geometry(labels):
    total=0; pts=0; outside=0; any_label=0; contaminated=0; contaminated_offset=0; outside_offset=0; side=[]
    for f in labels:
        boxes=np.array(f["truth"]).reshape(-1,4)
        for i in np.flatnonzero(groups(f)["slender"]):
            total+=1
            a,b=boxes[i].reshape(2,2); wh=b-a
            side.append(wh.min()/3.2)
            long=int(wh.argmax()); short=1-long
            q=np.tile((a+b)/2,(6,1))
            q[:,long]+=np.tile([-.35,0.,.35],2)*wh[long]
            q[:,short]+=np.repeat([-.75,.75],3)*wh[short]
            mask=np.arange(len(boxes))!=i
            def count(z):
                good=((z>=16)&(z<656)).all(1)
                hit=((z[:,None,:]>=boxes[None,:,:2])&(z[:,None,:]<boxes[None,:,2:])).all(2)
                return int((~good).sum()),(hit[:,mask].any(1)&good)
            o,h=count(q);oo,hh=count(q+4)
            pts+=len(q); outside+=o; contaminated+=int(h.sum());any_label+=int(h.any())
            contaminated_offset+=int(hh.sum());outside_offset+=oo
    return dict(frame="unaugmented_train_only",n=total,points=pts,outside=outside,other_instance=contaminated,
                instances_with_contamination=any_label,outside_plus4=outside_offset,other_instance_plus4=contaminated_offset,
                short_px_p10_p50_p90=np.percentile(side,[10,50,90]))

def coverage(k):
    folder=C.R/f"nested_neu_axis_outer{k}"
    control=C.R/f"nested_neu_student{k}"
    a=C.load(folder/"record.json"); b=C.load(control/"record.json")
    assert a["lock"]==C.sha(LOCK)
    assert a["status"]==b["status"]=="completed" and a["updates"]==b["updates"]==835
    for t in ("name","data"):
        for z in (a,b): del z["spec"][t]
    assert a["spec"]==b["spec"] and not a["spec"]["val"] and a["spec"]["seed"]==912+k
    m=C.load(folder/"membership.json")
    assert m==C.load(control/"membership.json")==E.L.split("neu","student",k)
    assert not set(m["train"]).intersection(m["held"])
    files=[folder/p for p in ("membership.json","record.json","results.csv","transfer.json","weights/last.pt")]
    avg=[];steps=0
    for e in range(1,61):
        ep=f"coverage/epoch{e:03d}.json"; npz=folder/f"coverage/transfer{e:03d}.npz"
        files.extend((folder/ep,npz))
        aa,bb=(C.load(h/ep) for h in (folder,control))
        for name in ("epoch","primary","labels","training_boxes","optimizer_steps","teacher","batches"):
            assert aa[name]==bb[name],(k,e,name)
        assert sorted(aa["primary"])==sorted(m["train"])
        with np.load(npz,allow_pickle=False) as data:
            for p in ("rows","batches","epoch_mean","step_states"):
                assert np.isfinite(data[p]).all()
            assert len(data["batches"])==aa["batches"]
            steps+=aa["mean"]["mean_steps"]
            assert steps==int(data["cumulative_steps"])==aa["optimizer_steps"]
        avg.append(aa["loss"][-1])
    assert steps==835 and np.isfinite(avg).all()
    return dict(files=C.hashes(files),updates=steps,seconds=a["seconds"],seed=a["spec"]["seed"],
                coverage_and_labels_equal_epochs=60,contrast_epoch_mean=avg,train=len(m["train"]),held=len(m["held"]))

@torch.inference_mode()
def capture(arm,k,names):
    net,ck=E.load_checkpoint(E.model_path(arm,k),device="cuda:0",fuse=True)
    assert ck["training_only"] and ck["epoch"]==59 and ck["nesting"]==("neu","student",k)
    net.float().eval();ds=[]
    from ultralytics.utils.nms import non_max_suppression
    for i in range(0,len(names),8):
        x=E.pixels(names[i:i+8]); y=net(x)[0]
        ds.extend(a.cpu().numpy() for a in non_max_suppression(y,0.001,0.70,multi_label=True,max_det=300))
    if arm=="base":
        ns,z,_=C.training_obs("neu",k,"student")
        assert names==ns
        for p,q in zip(ds,samples.native(z),strict=True): np.testing.assert_array_equal(p,q)
    return dict(names=np.asarray(names),length=np.asarray(list(map(len,ds))),rows=np.concatenate(ds))

def run(replay):
    C.guard();torch.set_num_threads(2)
    C.check(C.load(LOCK)["files"])
    first=C.load(D/"outer_eval.json")
    order,counts,sizes=S.samples("neu")
    results={};curves={};controls={};cache={};records={}
    files=[Path(__file__),Path(E.__file__),D/"outer_eval.json",D/"neu_protocol.md",LOCK,
           Path(C.__file__),Path(S.__file__),C.ROOT/"scripts/metrics.py",C.FOLDS["neu"]]
    for k in range(3):controls[k]=coverage(k)
    for arm in ("base","axis"):
        frames=[];by_fold=[]
        for k in range(3):
            names=E.L.split("neu","student",k)["held"]
            assert C.sha(E.model_path(arm,k))==first["files"][arm][k]
            path=R/f"{arm}{k}.npz"
            if not replay: C.save_np(path,**capture(arm,k,names))
            cache[path.relative_to(C.ROOT).as_posix()]=C.sha(path)
            with np.load(path,allow_pickle=False) as a:
                assert names==a["names"].tolist() and len(a["rows"])==a["length"].sum()
                rows=np.split(a["rows"],a["length"].cumsum()[:-1])
            ann=C.labels("neu",names)
            assert ann==samples.annotations(names)
            record=C.record("neu",ann,rows)
            by_fold.append(C.point(record))
            frames+=record["frames"]
        r=records[arm]=dict(record,frames=sorted(frames,key=lambda x:x["name"]))
        assert order==[f["name"] for f in r["frames"]]
        v,curves[arm]=S.evaluate(r,counts)
        assert C.dumps(v)==C.dumps(first["arms"][arm])
        results[arm]=dict(folds=by_fold,score=v["score"],operating=v["operating"])
        C.save_np(R/(arm+"_curves.npz"),**curves[arm])
        print(arm,v["score"],flush=True)
    delta=S.difference(curves["axis"],curves["base"]); assert delta==first["axis_minus_base"]
    ok=dict(amplitude=delta["slender"]["delta"]>=1.1254,positive_lower=delta["slender"]["source95"][0]>0,
            all_tolerance=delta["all"]["delta"]>=-.5)
    result=dict(files=C.hashes(files),weights=first["files"],coverage=controls,cache=cache,results=results,delta=delta,
                geometry=geometry(records["base"]["frames"]),paired=common_errors(records["base"],records["axis"]),
                training_only=True,base_matches_archived_student=True,sources=sizes,conditions=ok,
                decision="go_neu" if all(ok.values()) else "stop_train_only")
    C.save(D/"audit_axis.json",result)
    print(result["decision"],ok,result["geometry"],flush=True)

if __name__=="__main__":
    assert sys.argv[1] in ("capture","verify")
    run(sys.argv[1]=="verify")
