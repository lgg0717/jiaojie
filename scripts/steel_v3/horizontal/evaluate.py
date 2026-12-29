"""Replay every checkpoint using one evaluation path, including R0, S and D3."""
from .base import *
from scripts.steel_v3 import gain_formal_native as F
from scripts.steel_v3.gain_formal_native import R,A,S,H,T,ST,load_checkpoint
from scripts import metrics as M
from models.steel_v3.external_light import AlignedLSCD
import numpy as np
import torch
import sys

ARMS=("R0","S","D3","v8","v26","light","v26_e2e")
HIST={"R0":"r0","S":"student","D3":"full"}
LABELS=dict(R0="YOLO11n",S="S",D3="D3",v8="YOLOv8n",v26="YOLO26n",light="LightSDD",v26_e2e="YOLO26n-E2E")


def seeds(d,a):
    return R.ids(d,HIST.get(a,a))


def archive(d,role,a,s):
    assert a in HIST and role in R.ROLES
    p=R.ref(d,role,HIST[a],s) if a!="D3" else R.target(B.FROZEN,d,role,s,"full")
    assert C.sha(p)==C.load(B.HIST/d/(role+".json"))["files"][B.rel(p)]
    rec=C.readgz(p)
    assert rec["dataset"]==d and rec["seed"]==s and rec["names"]==C.NAMES[d] and rec["arguments"]["split"]=="val"
    return rec


def weight(d,role,a,s):
    assert d in DATASETS and role in R.ROLES and a in ARMS and s in seeds(d,a)
    if a in HIST:
        kind=a if a!="D3" else "S"
        row,=[r for r in B.read_csv(B.OUT/"files.csv") if r["ds"]==d and r["arm"]==kind and int(r["seed"])==s and r["role"]==role]
        p=ROOT/row["file"]
        assert C.sha(p)==row["sha256"]
        return p
    arm="v26" if a=="v26_e2e" else a
    return finished(d,arm,s)/"weights"/(role+".pt")


def net_at(p,d,a,device="cuda:0",fuse=True):
    net=load_checkpoint(p,device=device,fuse=False)[0].float().eval().requires_grad_(False)
    assert net.names==dict(enumerate(C.NAMES[d]))
    if a=="v26_e2e":
        assert net.model[-1].one2one_cv2 is not None
        net.end2end=True
    if isinstance(net.model[-1],AlignedLSCD):
        net.model[-1].return_raw=False
    assert bool(net.end2end)==(a=="v26_e2e")
    if fuse:
        net.fuse(verbose=False)
    return net


def measure(r):
    g={k:M.group_metrics(r,k)[0] for k in ("all","slender","other")}
    full=g["all"]
    small=g["slender"]
    op=ST.rates(r,"slender")["slender_50"]
    allop=ST.rates(r,"all")["all_50"]
    return dict(map50=100*full["macro_ap50"],all=100*full["macro_ap"],slender=100*small["weighted_ap"],
                slender_without_dominant=100*small["without_dominant"],other=100*g["other"]["weighted_ap"],
                slender_r50=op["recall"],fp_per_image=allop["fp_per_image"],slender_fp_per_image=op["fp_per_image"])


def path(d,role,a,s):
    return WORK/"predictions"/d/role/f"s{s}"/(a+".json.gz")


def read(d,role,a,s):
    p=path(d,role,a,s)
    doc=C.load(p.with_suffix(".check"))
    assert doc["job"]==[d,role,a,s] and doc["protocol"]==C.sha(LOCK)
    C.check(doc["files"])
    r=C.readgz(p)
    assert r["dataset"]==d and r["seed"]==s and r["names"]==C.NAMES[d]
    return r


def setup(d):
    L=check()
    assert splits(d)==L["split_checks"][d]
    R.init()
    T.init()
    assert T.P.flags()==C.load(F.lockfile(d))["precision_flags"]
    T.check(d,"full")
    for role in R.ROLES:
        C.check(C.load(B.HIST/d/(role+".json"))["files"])


@torch.inference_mode()
def replay(d,role,a,s,origin):
    dst=path(d,role,a,s)
    meta=dst.with_suffix(".check")
    if meta.exists():
        read(d,role,a,s)
        return
    p=weight(d,role,a,s)
    net=net_at(p,d,a)
    deps=[Path(__file__),p,LOCK,B.OUT/"files.csv",Path(F.__file__),Path(R.__file__),
          Path(M.__file__),Path(H.__file__),Path(A.__file__),Path(A.V.__file__),Path(ST.__file__)]
    if a=="D3":
        head=T.restore(d,None,s,"gain")
        rp=T.receipt(d,None,s,"gain")
        deps.extend([rp,rp.with_suffix(".npz")])
    outputs=[]
    for j in range(0,len(origin["frames"]),8):
        frames=origin["frames"][j:j+8]
        x=A.V.tensor([A.get(d,f["name"]) for f in frames],d,"cuda:0")
        y=net(x)[0]
        if a=="v26_e2e":
            assert y.shape==(len(x),300,6) and y.isfinite().all()
            rows=[r[r[:,4]>.001].cpu().numpy() for r in y]
        else:
            assert y.shape[1]==4+len(C.NAMES[d]) and y.isfinite().all()
            if a=="D3":
                y=head(y,x)
            rows=H.nms(y.clone())
        assert len(rows)==len(frames)
        outputs.extend(rows)
    assert len(outputs)==COUNTS[d][1]
    ref=dict(origin,seed=s,epoch=None)
    run=R.save(dst,LOCK,ref,outputs,f"horizontal_{d}_{a}_{role}_{s}",C.sha(p))
    assert ST.EF.identity(origin)==ST.EF.identity(run)
    scores=measure(run)
    drift={}
    if a in HIST:
        old=archive(d,role,a,s)
        assert ST.EF.identity(old)==ST.EF.identity(run)
        previous=measure(old)
        drift={k:scores[k]-previous[k] for k in scores}
    C.save(meta,dict(job=[d,role,a,s],protocol=C.sha(LOCK),frames=len(outputs),
                     boxes=sum(len(x) for x in outputs),scores=scores,archive_delta=drift,files=C.hashes([*deps,dst])))
    print(C.stamp(),d,role,a,s,round(scores["all"],4),round(scores["slender"],4),flush=True)


def main():
    ds=sys.argv[1]
    assert ds in DATASETS
    setup(ds)
    which=sys.argv[2:] or ARMS
    for role in R.ROLES:
        origins={s:archive(ds,role,"R0",s) for s in seeds(ds,"R0")}
        for a in which:
            for s in seeds(ds,a):
                replay(ds,role,a,s,origins[s])


if __name__=="__main__":
    main()
