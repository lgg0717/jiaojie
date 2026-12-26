"""NEU outer-fold training for the training-only axial contrast mechanism."""
from __future__ import annotations
from pathlib import Path
import sys, hashlib, json, platform
from copy import deepcopy
import torch
from scripts.contour_nested import train as T, layout as L, initial
from scripts.contour_nested.train import Isolated
from scripts.train import write_json
from models.transverse.loss import Transfer
from models.regression import make_criterion
from models.steel_v3.axis_contrast import AxisContrast
from ultralytics.utils import DEFAULT_CFG

ROOT=L.ROOT
OUT=ROOT/"reports/steel_v3"
RUN=ROOT/"runs"
LOCK=OUT/"neu_train_lock_v2.json"

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def inputs():
    files=[Path(__file__),ROOT/"models/steel_v3/axis_contrast.py",Path(T.__file__),Path(L.__file__),Path(initial.__file__),
           L.MEM,L.DOC,L.STEEL,L.TRANSFER,ROOT/"models/transverse/loss.py",ROOT/"models/regression.py",
           ROOT/"scripts/crossfit/trial.py",ROOT/"scripts/train.py"]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}

def lock():
    assert not LOCK.exists()
    L.verify(); initial.verify()
    obj=dict(created=T.timestamp(),dataset="neu",role="outer",folds=[0,1,2],seed_base=912,
             epochs=60,feature_level="P3",slender_ratio=4.0,inner_fraction_long=.70,
             short_band_gap=.25,margin=.20,gain=.08,validation=False,training_only=True,files=inputs())
    OUT.mkdir(parents=True,exist_ok=True)
    LOCK.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf8")
    print("lock",sha(LOCK),flush=True)

class AxisOuter(Isolated):
    def _setup_train(self):
        super()._setup_train()
        assert self.compact and isinstance(self.model.criterion, Transfer)
        self.model.criterion=AxisContrast(self.model.criterion,gain=.08,margin=.20)

def make_batch(ds,k):
    info=initial.check(ds,k)
    examples=[(ROOT/f"data/{ds}/images/train"/n,None,None) for n in info["fit"][:4]]
    x,y,_=next(initial.read_images(ds,examples,4))
    keep=y[:,:,3]>0
    return dict(img=x,batch_idx=keep.nonzero()[:,0].float(),cls=y[keep][:,:1],bboxes=(y[keep][:,1:]/640))

def probe(device="cuda:0"):
    assert LOCK.exists() and json.loads(LOCK.read_text("utf8"))["files"]==inputs()
    ds,k="neu",0
    student,info=initial.restore(ds,k)
    student.args=deepcopy(DEFAULT_CFG); student.train().to(device)
    teacher=initial.reference(ds,k,device)
    native=make_criterion(student,"span")
    student.criterion=AxisContrast(Transfer(native,teacher,"full"),gain=.08,margin=.20)
    batch={q:(v.to(device) if torch.is_tensor(v) else v) for q,v in make_batch(ds,k).items()}
    student.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=True):
        result=student(batch)[0]
    assert result.isfinite().all() and len(student.criterion.axis_records)>0
    result.sum().backward()
    grads=[p.grad for p in student.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
    stats=student.criterion.axis_records[-1]
    assert stats["count"]>0 and stats["positive"]>=-1 and stats["negative"]<=1
    out=dict(loss=result.detach().float().tolist(),axis=stats,gradients=len(grads),teacher_sha=info["teacher_state"])
    print(json.dumps(out,ensure_ascii=False),flush=True)
    return out

def run(k):
    assert json.loads(LOCK.read_text("utf8"))["files"]==inputs() and k in range(3)
    folder=RUN/f"nested_neu_axis_outer{k}"
    assert not folder.exists()
    folder.mkdir(parents=True,exist_ok=False)
    subset=L.subset(folder,"neu","student",k,True)
    cfg=T.settings("neu","student",k,folder,subset)
    r=dict(status="running",lock=sha(LOCK),started=T.timestamp(),spec=cfg.copy(),pid=__import__("os").getpid(),name=folder.name,
           torch=torch.__version__,gpu=torch.cuda.get_device_name(0),python=platform.python_version(),ultralytics=T.ultralytics.__version__)
    write_json(folder/"record.json",r)
    try:
        t=AxisOuter("neu","student",k,cfg)
        t.permitted={folder/"subset/images/train"/n for n in L.split("neu","student",k)["train"]}
        t.add_callback("on_train_epoch_start",T.start); t.add_callback("on_train_epoch_end",T.finish)
        assert t.save_dir.resolve()==folder and not t.resume and not t.args.val
        t.train()
        rows=T.history(folder)
        assert len(rows)==60 and t.last.exists()
        r.update(status="completed",finished=T.timestamp(),epochs=len(rows),last_sha256=sha(t.last),updates=t.ema.updates,seconds=float(rows[-1]["time"]))
    except BaseException as exc:
        r.update(status="interrupted",stopped=T.timestamp(),error=repr(exc)); raise
    finally: write_json(folder/"record.json",r)
    print(folder.name,"completed",flush=True)

def inspect(k):
    folder=RUN/f"nested_neu_axis_outer{k}"
    r=json.loads((folder/"record.json").read_text("utf8"))
    assert r["status"]=="completed" and r["lock"]==sha(LOCK) and r["last_sha256"]==sha(folder/"weights/last.pt")
    rows=T.history(folder); assert len(rows)==60
    with torch.no_grad():
        net,ck=__import__("ultralytics.nn.tasks",fromlist=["load_checkpoint"]).load_checkpoint(folder/"weights/last.pt",device="cpu",fuse=False)
    assert ck["training_only"] and ck["nesting"]==("neu","student",k)
    print(folder.name,dict(seconds=r["seconds"],updates=r["updates"],last=sha(folder/"weights/last.pt")),flush=True)

if __name__=="__main__":
    assert __debug__ and Path.cwd()==ROOT and sys.dont_write_bytecode
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action=="lock":lock()
    elif action=="probe":probe(sys.argv[2] if len(sys.argv)>2 else "cuda:0")
    elif action=="run":run(int(sys.argv[2]))
    elif action=="inspect":inspect(int(sys.argv[2]))
    else: raise SystemExit("lock, probe, run k or inspect k")
