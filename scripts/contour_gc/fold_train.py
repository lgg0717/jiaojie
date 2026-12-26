"""Three fixed 100-epoch GC10 train-only fits. No validation loader, early stopping or best weights."""
from scripts.contour_gc.partition import (ROOT,RUNS,DATA,OUT,REF,FOLDS,INDEX,PIXELS,Path,sys,table,membership,private,
    UsePrivate,read_json,digest,signed,put,torch,ultralytics,yaml,np,YOLODataset)
from scripts.contour_gc.protocol import DOC,baseline,history
from scripts.crossfit.trial import FoldTrainer
from scripts.train import write_json,timestamp
from ultralytics.nn.tasks import load_checkpoint
import os,subprocess,platform,random
from copy import deepcopy
from math import ceil

LOCK=OUT/"fold_lock.json"
PROBE=OUT/"fold_probe.json"
RECIPE=ROOT/"configs/steel.yaml"
PRE=ROOT/"weights/yolo11n.pt"
FILES=("transfer.json","results.csv","membership.json","args.yaml","subset/subset.yaml","subset/train.gray")


class CoilFit(UsePrivate,FoldTrainer):
    def preprocess_batch(self,batch):
        self.primary.extend(Path(p).name for p in batch["im_file"])
        return super().preprocess_batch(batch)


def inputs():
    deps=["scripts/contour_gc/protocol.py","scripts/contour_gc/partition.py","scripts/status.py",
          "scripts/support.py","scripts/train.py","scripts/crossfit/trial.py","scripts/crossfit/folds.py",
          "models/steel.py","evidence/baseline.json"]
    package=ROOT/".venv/Lib/site-packages/ultralytics"
    lib=["engine/trainer.py","data/base.py","data/augment.py","data/dataset.py","models/yolo/detect/train.py",
         "utils/loss.py","nn/modules/head.py"]
    return signed([Path(__file__),DOC,REF,FOLDS,DATA,INDEX,PIXELS,PRE,RECIPE,*[ROOT/p for p in deps],*[package/p for p in lib]])


def verify():
    s=read_json(LOCK)
    assert s["files"]==inputs() and s["probe"]==digest(PROBE) and s["seeds"]==[912,913,914]
    assert s["epochs"]==100 and s["validation"] is False
    baseline("best")
    return table(True)


def work(k):
    assert k in (0,1,2)
    return RUNS/f"cf_gc10_fold{k}"


def start(t):
    t.primary=[]


def finish(t):
    assert len(t.train_loader)==ceil(len(t.permitted)/16)
    assert len(t.primary)==len(t.permitted) and set(t.primary)=={p.name for p in t.permitted}
    a=t.tloss
    if isinstance(a,dict): a=torch.stack([v.detach().reshape(()) for v in a.values()])
    assert torch.isfinite(a).all()
    print(timestamp(),t.save_dir.name,t.epoch+1,a.detach().float().tolist(),flush=True)


def equivalent(loader,n=192):
    def trial(d):
        random.seed(540)
        np.random.seed(540)
        torch.manual_seed(540)
        ans=[]
        for i in np.random.default_rng(540).permutation(len(d))[:n]:
            row=d[int(i)]
            ans.append(tuple(row[k].clone() for k in ("img","cls","bboxes","batch_idx")))
        return ans
    a=deepcopy(loader.dataset)
    b=deepcopy(a)
    b.__class__=YOLODataset
    assert not len(b.buffer) and not len(a.buffer)
    ref=trial(b)
    out=trial(a)
    for x,y in zip(ref,out,strict=True):
        assert all(torch.equal(u,v) for u,v in zip(x,y,strict=True))
    assert a.buffer==b.buffer
    return len(out)


def inspect(k):
    path=work(k)
    meta=read_json(path/"record.json")
    assert meta["status"]=="completed" and meta["seed"]==912+k and meta["lock"]==digest(LOCK)
    assert len(history(path))==100 and not (path/"weights/best.pt").exists()
    assert meta["last"]==digest(path/"weights/last.pt") and meta["files"]=={f:digest(path/f) for f in FILES}
    assert read_json(path/"membership.json")==membership(k)
    assert read_json(OUT/f"train{k}.json")["record"]==digest(path/"record.json")
    return meta


def run(k,probe):
    torch.set_num_threads(2)
    assert ultralytics.__version__=="8.4.192" and torch.cuda.is_bf16_supported()
    assert digest(PRE)==read_json(ROOT/"evidence/baseline.json")["weights"]["weights/yolo11n.pt"]
    if probe:
        table(True)
    else:
        verify()
        for i in range(k): inspect(i)
    path=RUNS/f"cf_gc10_probe_{os.getpid()}" if probe else work(k)
    path.mkdir(parents=True,exist_ok=False)
    spec=private(path,k,True)
    cfg=yaml.safe_load(RECIPE.read_text("utf-8-sig"))
    assert cfg["epochs"]==100 and cfg["batch"]==16 and not cfg["cache"]
    cfg.update(project=str(RUNS),name=path.name,exist_ok=True,data=str(spec),model="yolo11n.yaml",
               pretrained=str(PRE),seed=912+k,val=False,save=False)
    if probe: cfg.update(workers=0,batch=2)
    meta=dict(lock=None if probe else digest(LOCK),fold=k,seed=912+k,spec=cfg.copy(),status="running",
              pid=os.getpid(),started=timestamp(),torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
              python=platform.python_version(),ultralytics=ultralytics.__version__,cuda=torch.version.cuda)
    write_json(path/"record.json",meta)
    try:
        t=CoilFit("r0","base",cfg)
        assert t.save_dir.resolve()==path and not t.resume and not t.args.val
        t.permitted={path/"subset/images/train"/n for n in membership(k)["train"]}
        if probe:
            t._setup_train()
            matches=equivalent(t.train_loader)
            start(t)
            batch=t.preprocess_batch(next(iter(t.train_loader)))
            checks=[]
            for mixed in (False,True):
                t.model.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=mixed):
                    loss=t.model(batch)[0].sum()
                loss.backward()
                grads=[p.grad for p in t.model.parameters() if p.grad is not None]
                assert loss.isfinite() and grads and all(g.isfinite().all() for g in grads)
                checks.append(dict(bf16=mixed,loss=loss.item(),gradients=len(grads)))
            assert not t.last.exists() and len(t.test_loader)==0 and t.model.model[-1].nc==10
            meta.update(status="preflight",checks=checks,augmentation_matches=matches,finished=timestamp())
            print(checks,matches,flush=True)
        else:
            t.add_callback("on_train_epoch_start",start)
            t.add_callback("on_train_epoch_end",finish)
            t.train()
            rows=history(path)
            assert len(rows)==100 and not any("val/" in key for key in rows[0])
            model,ckpt=load_checkpoint(t.last,device="cpu",fuse=True)
            assert ckpt["training_only"] and ckpt["epoch"]==99 and ckpt["updates"]>0
            with torch.inference_mode(): out=model(torch.zeros((1,3,640,640)))[0]
            assert out.shape==(1,14,8400) and out.isfinite().all()
            assert read_json(path/"transfer.json")["loaded_parameters"]==2546000
            meta.update(status="completed",last=digest(t.last),updates=ckpt["updates"],epochs=100,
                        seconds=float(rows[-1]["time"]),finished=timestamp(),files={f:digest(path/f) for f in FILES})
    except BaseException as exc:
        meta.update(status="interrupted",error=repr(exc),stopped=timestamp())
        raise
    finally:
        write_json(path/"record.json",meta)
    record=digest(path/"record.json")
    if probe:
        put(PROBE,dict(path=path.name,record=record,files=inputs(),checks=checks,augmentation_matches=matches))
    else:
        put(OUT/f"train{k}.json",dict(record=record,fold=k,weight=meta["last"],updates=meta["updates"],
            seconds=meta["seconds"],seed=912+k,lock=digest(LOCK)))
        print(inspect(k)["last"],flush=True)


def main():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    action=sys.argv[1]
    if action=="probe": run(0,True)
    elif action=="lock":
        assert not LOCK.exists() and not any(work(k).exists() for k in range(3))
        p=read_json(PROBE)
        assert p["files"]==inputs() and p["augmentation_matches"]>=192
        assert digest(RUNS/p["path"]/"record.json")==p["record"]
        put(LOCK,dict(files=inputs(),probe=digest(PROBE),created=timestamp(),seeds=[912,913,914],
                      validation=False,epochs=100,last_only=True))
        verify()
        print(digest(LOCK),flush=True)
    elif action=="train": run(int(sys.argv[2]),False)
    else:
        assert action in ("series","verify")
        verify()
        for k in range(3):
            if action=="series" and not work(k).exists():
                subprocess.run([sys.executable,"-B","-u","-m","scripts.contour_gc.fold_train","train",str(k)],check=True)
            v=inspect(k)
            if action=="verify": private(work(k),k,False)
            print(k,v["last"],v["seconds"],flush=True)


if __name__=="__main__": main()
