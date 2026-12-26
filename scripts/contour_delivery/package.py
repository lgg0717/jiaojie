"""Create local inference packages without a teacher, training labels, pickled modules or optimizer."""
from scripts.train import torch,ultralytics,timestamp
from scripts.status import ROOT,RUNS,digest,read_json
from scripts.crossfit.folds import put
from scripts.contour.source import records
from models import contour_runtime as rt
from ultralytics.nn.tasks import load_checkpoint
from pathlib import Path
import sys,shutil,hashlib
import numpy as np
import cv2

EXPORT=RUNS/"contour_packages"
OUT=ROOT/"reports/contour_delivery"
SEEDS=(42,43,44)


def folder(ds,s,role="best"):
    assert ds in rt.SHAPES and s in SEEDS and role in ("best","last")
    return EXPORT/f"{ds}_s{s}_{role}"


def artifacts(ds,s,role):
    p="contour" if ds=="neu" else "contour_gc"
    det=f"xr_neu_flat_s{s}" if ds=="neu" else f"flat_gc10_recovery_s{s}"
    base=ROOT/"reports"/p
    dec=read_json(base/"main/decision.json")
    assert dec["study"]==digest(base/"study_lock.json") and dec["seeds"]==list(SEEDS)
    row=next(r for r in dec["records"] if r["seed"]==s and r["role"]==role)
    paths=(RUNS/det/f"weights/{role}.pt",RUNS/f"{p}_priors/aligned_s{s}/last.npz",
           RUNS/f"{p}_fit/fusion_aligned_s{s}.npz")
    assert digest(paths[0])==row["detector"]==read_json(RUNS/det/"record.json")[role+"_sha256"]
    assert digest(paths[1])==read_json(paths[1].parent/"receipt.json")["sha256"]
    assert digest(paths[2])==read_json(base/"fitted.json")["files"][paths[2].relative_to(ROOT).as_posix()]
    pred=RUNS/f"contour_{ds}_main_s{s}"/role/"predictions.json.gz"
    assert digest(pred)==row["files"][pred.name]
    r=records(pred)
    assert r["sha256"]==row["deployment"] and r["student_sha256"]==row["detector"]
    return base,row,paths,r


def export(ds,s,role):
    dest=folder(ds,s,role)
    base,row,paths,r=artifacts(ds,s,role)
    net=load_checkpoint(paths[0],device="cpu",fuse=False)[0].float().eval()
    assert net.model[-1].dfl.mode=="span" and net.yaml["steel_architecture"]=="section"
    assert [net.names[i] for i in range(len(r["names"]))]==r["names"]
    # Store in half precision only when the numeric checkpoint was already exactly FP16.
    state={}
    for k,v in net.state_dict().items():
        t=v.cpu()
        if t.is_floating_point() and torch.equal(t,t.half().float()): t=t.half()
        state[k]=t.numpy()
    if not (dest/"manifest.json").is_file():
        dest.mkdir(parents=True,exist_ok=False)
        with (dest/"detector.npz").open("xb") as f: np.savez_compressed(f,**state)
        shutil.copyfile(paths[1],dest/"axis.npz")
        shutil.copyfile(paths[2],dest/"trees.npz")
    meta=dict(format=1,dataset=ds,names=r["names"],readout=rt.SPEC,seed=s,role=role,epoch=row["epoch"],
              deployment=row["deployment"],source=digest(base/"main/decision.json"),study=digest(base/"study_lock.json"),
              inputs={f.relative_to(ROOT).as_posix():digest(f) for f in paths},
              files={n:digest(dest/n) for n in rt.FILES},shape=rt.SHAPES[ds][0],device_precision="FP32",
              ultralytics=ultralytics.__version__,torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__)
    put(dest/"manifest.json",meta)
    rt.check(dest)
    with np.load(dest/"detector.npz",allow_pickle=False) as f:
        assert set(f.files)==set(state)
        for k,t in net.state_dict().items(): np.testing.assert_array_equal(f[k],t.numpy())
    assert digest(paths[1])==digest(dest/"axis.npz") and digest(paths[2])==digest(dest/"trees.npz")
    print(dest.name,sum((dest/q).stat().st_size for q in rt.FILES),digest(dest/"manifest.json"),flush=True)


def image(ds,n,part):
    assert ds in rt.SHAPES and part in ("train",{"neu":"val","gc10":"valid"}[ds])
    path=ROOT/"data"/ds/"images"/part/n
    assert Path(n).name==n and path.resolve()==path and path.suffix==".jpg"
    x=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    assert x.shape==(*rt.SHAPES[ds][0],3)
    return x


def audit(ds,s,role):
    dest=folder(ds,s,role)
    base,row,paths,record=artifacts(ds,s,role)
    net=rt.Detector(dest,"cuda:0")
    part={"neu":"val","gc10":"valid"}[ds]
    assert net.meta["deployment"]==row["deployment"] and net.meta["seed"]==s
    n=boxes=0; absolute=np.zeros(6,dtype=np.float64)
    rows=record["frames"]
    for i in range(0,len(rows),8):
        y=rows[i:i+8]
        x=net.tensor([image(ds,f["name"],part) for f in y])
        actual=net.forward(x)
        for a,f in zip(actual,y,strict=True):
            b=np.column_stack((np.asarray(f["boxes"]).reshape(-1,4),f["scores"],f["classes"])).astype(np.float32)
            np.testing.assert_array_equal(a,b)
            if len(a): absolute=np.maximum(absolute,np.abs(a-b).max(0))
            n+=1;boxes+=len(a)
    assert n=={"neu":144,"gc10":230}[ds]
    put(OUT/f"{dest.name}.json",dict(dataset=ds,seed=s,role=role,frames=n,boxes=boxes,max_error=absolute.tolist(),
        device=torch.cuda.get_device_name(),manifest=digest(dest/"manifest.json"),batch=8,precision="FP32",
        code={f.relative_to(ROOT).as_posix():digest(f) for f in (Path(__file__),Path(rt.__file__))},
        reference=row["files"]["predictions.json.gz"],exact=True))
    print(dest.name,n,boxes,absolute.tolist(),flush=True)


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2);cv2.setNumThreads(1)
    action,ds,role=sys.argv[1:4]
    assert action in ("export","audit")
    for s in list(map(int,sys.argv[4:])) or SEEDS:
        (export if action=="export" else audit)(ds,s,role)
