"""Isolated inner bases and outer compact students. Never evaluates or selects a checkpoint."""
from scripts.contour_nested import layout as L,initial
from scripts.contour_nested.layout import (ROOT,RUNS,OUT,NC,DATA,ORDER,PRE,STEEL,TRANSFER,Path,sys,np,
    yaml,history,read_json,digest,signed,put,timestamp,torch)
from scripts.crossfit.trial import FoldTrainer
from scripts.contour_gc.partition import UsePrivate
from scripts.train import ultralytics,write_json
from models.transverse.loss import Transfer
from models.repay.mean import EpochMean,check_mean
from models.regression import make_criterion
from scripts.transverse.verify_events import examine
from scripts.guided_train import state_hash
from scripts.subspace.diagnose import profile_model
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import DEFAULT_CFG
from copy import deepcopy
import os,platform,random,subprocess,math,hashlib

LOCK=OUT/"training_lock.json"
PROBE=OUT/"probe.json"


def inputs():
    paths=[Path(__file__),L.MEM,L.DOC,Path(L.__file__),Path(initial.__file__),initial.LOCK,OUT/"initial.json",STEEL,TRANSFER,PRE]
    paths.extend(ROOT/k for k in ("models/peer/network.py","models/regression.py","models/steel.py",
        "models/transverse/loss.py","models/transverse/projection.py","models/repay/mean.py","models/exposure/average.py",
        "scripts/transverse/verify_events.py","scripts/train.py","scripts/crossfit/trial.py","scripts/guided_train.py",
        "scripts/contour_gc/partition.py","scripts/status.py","scripts/subspace/diagnose.py"))
    package=ROOT/".venv/Lib/site-packages/ultralytics"
    paths.extend(package/k for k in ("engine/trainer.py","data/augment.py","data/base.py","data/dataset.py",
            "utils/loss.py","utils/torch_utils.py","models/yolo/detect/train.py","nn/modules/head.py"))
    for ds in DATA:
        for k in range(3):
            paths.extend(initial.path(ds,k)/name for name in ("initial.pt","summary.json","moments.npz"))
    return signed(paths)


def verify_lock():
    obj=read_json(LOCK)
    assert obj["files"]==inputs() and obj["probe"]==digest(PROBE) and obj["order"]==[list(x) for x in ORDER]
    assert obj["validation"] is False and obj["last_only"] and obj["teacher_last"] and obj["train_only"]
    assert read_json(PROBE)["inputs"]==obj["files"]
    initial.verify()
    return obj


def settings(ds,kind,k,folder,subset):
    cfg=yaml.safe_load(STEEL.read_text("utf-8-sig"))
    if kind=="student": cfg.update(yaml.safe_load(TRANSFER.read_text("utf-8-sig")))
    assert cfg["epochs"]==(60 if kind=="student" else 100)
    assert cfg["batch"]==16 and cfg["imgsz"]==640 and not cfg["cache"] and cfg["workers"]==2
    cfg.update(project=str(RUNS),name=folder.name,exist_ok=True,data=str(subset),model="yolo11n.yaml",
               pretrained=str(PRE) if kind=="inner" else False,seed=(1912 if kind=="inner" else 912)+k,
               val=False,save=False)
    return cfg


def probe():
    assert not PROBE.exists() and not LOCK.exists() and not any(L.run(*x).exists() for x in ORDER)
    initial.verify()
    reports={}
    for ds in DATA:
        student,info=initial.restore(ds,0)
        teacher=initial.reference(ds,0,"cuda:0")
        assert state_hash(teacher)==info["teacher_state"]
        student.args=deepcopy(DEFAULT_CFG)
        student=student.cuda().train()
        student.criterion=Transfer(make_criterion(student,"span"),teacher,"full")
        examples=[(ROOT/f"data/{ds}/images/train"/n,None,None) for n in info["fit"][:2]]
        x,y,_=next(initial.read_images(ds,examples,2))
        keep=y[:,:,3]>0
        batch=dict(img=x.cuda(),batch_idx=keep.nonzero()[:,0].float().cuda(),cls=y[keep][:,:1].cuda(),
                   bboxes=(y[keep][:,1:]/640).cuda())
        rows=[]
        for mixed in (False,True):
            student.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=mixed):
                loss=student(batch)[0].sum()
            loss.backward()
            gradients=[v.grad for v in student.parameters() if v.grad is not None]
            assert loss.isfinite() and gradients and all(v.isfinite().all() for v in gradients)
            assert not teacher.training and not any(v.requires_grad or v.grad is not None for v in teacher.parameters())
            traced=student.criterion.drain()
            assert len(traced["batches"])==1 and np.isfinite(traced["rows"]).all()
            rows.append(dict(bf16=mixed,loss=loss.item(),gradients=len(gradients),anchors=len(traced["rows"])))
        assert state_hash(teacher)==info["teacher_state"] and len(rows)==2
        reports[ds]=rows
        print(ds,rows,flush=True)
        del teacher,student,gradients,loss
    put(PROBE,dict(inputs=inputs(),checks=reports,created=timestamp(),optimizer_steps=0))


class Isolated(FoldTrainer):
    def __init__(self,ds,kind,k,cfg):
        self.ds,self.kind,self.fold=ds,kind,k
        self.compact=kind=="student"
        super().__init__("section" if self.compact else "r0","span" if self.compact else "base",cfg)

    def get_model(self,cfg=None,weights=None,verbose=True):
        assert self.data["nc"]==NC[self.ds] and not self.resume
        if not self.compact: return super().get_model(cfg,weights,verbose)
        net,r=initial.restore(self.ds,self.fold)
        put(self.save_dir/"transfer.json",dict(initial_state_sha256=r["initial_state"],parent=r["parent"],
            parameters=r["cost"][0],ops=r["cost"][1],loaded_parameters=r["cost"][0],loaded_tensors=len(net.state_dict()),
            source=digest(initial.path(self.ds,self.fold)/"summary.json"),initialized=[]))
        return net

    def _setup_train(self):
        super()._setup_train()
        assert not self.args.val and not self.resume and not self.scaler.is_enabled() and len(self.test_loader)==0
        assert len(self.train_loader)==math.ceil(len(self.permitted)/16) and self.train_loader.dataset.augment
        assert read_json(self.save_dir/"transfer.json")["initial_state_sha256"]==state_hash(self.model)
        if self.compact:
            self.readout=EpochMean()
            py,nr=random.getstate(),np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[self.device]):
                    teacher=initial.reference(self.ds,self.fold,self.device)
            finally:
                random.setstate(py);np.random.set_state(nr)
            self.origin=state_hash(teacher)
            assert self.origin==initial.check(self.ds,self.fold)["teacher_state"]
            assert self.model.names==teacher.names and state_hash(self.ema.ema)==state_hash(self.model)
            self.model.criterion=Transfer(self.model.criterion,teacher,"full")
            assert self.model.model[-1].dfl.mode==self.ema.ema.model[-1].dfl.mode=="span"
            assert not isinstance(self.ema.ema.criterion,Transfer)

    def preprocess_batch(self,batch):
        self.primary.extend(Path(n).name for n in batch["im_file"])
        self.training_boxes+=len(batch["bboxes"])
        for key in ("batch_idx","cls","bboxes"):
            self.label_hash.update(batch[key].contiguous().cpu().numpy().tobytes())
        return super().preprocess_batch(batch)

    def optimizer_step(self):
        super().optimizer_step()
        if self.compact:
            self.readout.after(self.model)
            assert self.readout.steps==self.ema.updates

    def validate(self):
        assert self.epoch+1==self.epochs and not self.args.val
        return {},None

    def save_model(self):
        assert self.epoch+1==self.epochs and self.fitness is None and self.best_fitness is None
        assert not self.last.exists() and not self.best.exists()
        m=deepcopy(self.ema.ema).cpu().half().eval().requires_grad_(False)
        assert not isinstance(getattr(m,"criterion",None),Transfer)
        m.criterion=None
        assert all(t.isfinite().all() for t in m.state_dict().values())
        with self.last.open("xb") as f:
            torch.save(dict(model=m,epoch=self.epoch,train_args=vars(self.args),version=ultralytics.__version__,
                updates=self.ema.updates,date=timestamp(),training_only=True,nesting=(self.ds,self.kind,self.fold)),f)
        return True

    def final_eval(self):
        assert self.last.is_file() and not self.best.exists() and self.epoch+1==self.epochs


class PrivateCoil(UsePrivate,Isolated): pass


def start(t):
    t.primary=[];t.training_boxes=0;t.label_hash=hashlib.sha256()
    if t.compact:
        t.readout.start(t.model,t.ema.ema)
        assert not t.model.criterion.observations


def finish(t):
    assert len(t.primary)==len(t.permitted) and set(t.primary)=={x.name for x in t.permitted}
    assert t.training_boxes>0
    vals=t.tloss
    if isinstance(vals,dict): vals=torch.stack([v.detach().reshape(()) for v in vals.values()])
    assert vals.isfinite().all()
    row=dict(epoch=t.epoch+1,primary=t.primary,training_boxes=t.training_boxes,labels=t.label_hash.hexdigest(),
             optimizer_steps=t.ema.updates,batches=len(t.train_loader),loss=vals.detach().float().tolist())
    directory=t.save_dir/"coverage"
    directory.mkdir(exist_ok=True)
    if t.compact:
        obj=t.model.criterion
        assert obj.mode=="full" and not obj.teacher.training
        assert not any(p.requires_grad or p.grad is not None for p in obj.teacher.parameters())
        if t.epoch in (0,59): assert state_hash(obj.teacher)==t.origin
        data=obj.drain()
        data.update(t.readout.finish(t.ema.ema))
        row.update(teacher=t.origin,mean=check_mean(data))
        assert len(data["batches"])==len(t.train_loader) and np.isfinite(data["batches"]).all()
        assert np.isfinite(data["rows"]).all()
        with (directory/f"transfer{t.epoch+1:03d}.npz").open("xb") as z: np.savez_compressed(z,**data)
    put(directory/f"epoch{t.epoch+1:03d}.json",row)
    print(timestamp(),t.save_dir.name,t.epoch+1,row["loss"],flush=True)


def receipt(ds,kind,k):
    return OUT/"training"/f"{ds}_{kind}{k}.json"


def inspect(ds,kind,k):
    folder=L.run(ds,kind,k)
    r=read_json(folder/"record.json")
    assert r["status"]=="completed" and r["lock"]==digest(LOCK) and r["name"]==folder.name
    assert r["spec"]==settings(ds,kind,k,folder,folder/"subset/subset.yaml")
    assert r["epochs"]==len(history(folder))==(60 if kind=="student" else 100)
    assert not (folder/"weights/best.pt").exists() and r["last"]==digest(folder/"weights/last.pt")
    assert read_json(folder/"membership.json")==L.split(ds,kind,k)
    a=read_json(receipt(ds,kind,k))
    assert a["files"]["record.json"]==digest(folder/"record.json") and a["lock"]==digest(LOCK)
    return r


def audit(ds,kind,k,full=False):
    folder=L.run(ds,kind,k)
    if full: L.subset(folder,ds,kind,k,False)
    r=read_json(folder/"record.json")
    assert r["status"]=="completed" and r["lock"]==digest(LOCK)
    rows=history(folder)
    assert len(rows)==r["epochs"] and not any(q.startswith(("val/","metrics/")) for q in rows[0])
    files=["record.json","results.csv","args.yaml","membership.json","transfer.json","subset/subset.yaml","weights/last.pt"]
    if ds=="gc10": files.append("subset/train.gray")
    ids=set(L.split(ds,kind,k)["train"])
    stats=[];count=0
    for e in range(1,len(rows)+1):
        p=f"coverage/epoch{e:03d}.json"
        a=read_json(folder/p)
        assert set(a["primary"])==ids and len(a["primary"])==len(ids) and a["epoch"]==e
        files.append(p)
        if kind=="student":
            w=f"coverage/transfer{e:03d}.npz"
            files.append(w)
            with np.load(folder/w,allow_pickle=False) as data:
                avg=check_mean(data)
                assert avg==a["mean"]
                count+=avg["mean_steps"]
                assert count==int(data["cumulative_steps"])==a["optimizer_steps"]
                report=examine(data,"full")
                assert report["batches"]==a["batches"] and report["full"]==report["added"]
                stats.append(dict(**avg,**report))
        else:
            assert a["optimizer_steps"]>count
            count=a["optimizer_steps"]
    assert count==r["updates"]
    m,ck=load_checkpoint(folder/"weights/last.pt",device="cpu",fuse=False)
    assert ck["training_only"] and ck["epoch"]==r["epochs"]-1 and ck["nesting"]==(ds,kind,k)
    assert ck["updates"]==count and not ck["train_args"]["val"]
    assert getattr(m.model[-1].dfl,"mode","base")==("span" if kind=="student" else "base")
    assert not any(hasattr(v,"teacher") for v in m.modules()) and all(x.isfinite().all() for x in m.state_dict().values())
    n,ops=profile_model(m)
    if kind=="student": ops+=51200
    assert (n,ops)==(L.COST[ds] if kind=="student" else L.BASE[ds])
    put(receipt(ds,kind,k),dict(lock=digest(LOCK),files={f:digest(folder/f) for f in files},
         seed=r["spec"]["seed"],seconds=r["seconds"],epochs=len(rows),events=stats,updates=count,cost=[n,ops]))
    print(timestamp(),folder.name,inspect(ds,kind,k)["last"],flush=True)


def run(ds,kind,k):
    verify_lock()
    assert torch.cuda.is_bf16_supported() and ultralytics.__version__=="8.4.192"
    folder=L.run(ds,kind,k)
    folder.mkdir(exist_ok=False)
    source=L.subset(folder,ds,kind,k,True)
    cfg=settings(ds,kind,k,folder,source)
    r=dict(status="running",lock=digest(LOCK),started=timestamp(),spec=cfg.copy(),pid=os.getpid(),name=folder.name,
           torch=torch.__version__,gpu=torch.cuda.get_device_name(0),python=platform.python_version(),
           ultralytics=ultralytics.__version__,cuda=torch.version.cuda)
    write_json(folder/"record.json",r)
    try:
        cls=PrivateCoil if ds=="gc10" else Isolated
        t=cls(ds,kind,k,cfg)
        assert t.save_dir.resolve()==folder and not t.resume and not t.args.val
        t.permitted={folder/"subset/images/train"/n for n in L.split(ds,kind,k)["train"]}
        t.add_callback("on_train_epoch_start",start)
        t.add_callback("on_train_epoch_end",finish)
        t.train()
        a=history(folder)
        assert len(a)==t.epochs and t.last.exists()
        r.update(status="completed",finished=timestamp(),epochs=len(a),last=digest(t.last),updates=t.ema.updates,
                 seconds=float(a[-1]["time"]))
    except BaseException as exc:
        r.update(status="interrupted",stopped=timestamp(),error=repr(exc))
        raise
    finally:
        write_json(folder/"record.json",r)
    audit(ds,kind,k)


def main():
    assert __debug__ and Path.cwd()==ROOT and sys.dont_write_bytecode
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action=="probe": probe()
    elif action=="lock":
        assert not LOCK.exists() and not any(L.run(*x).exists() for x in ORDER)
        L.verify();initial.verify()
        assert read_json(PROBE)["inputs"]==inputs()
        put(LOCK,dict(files=inputs(),probe=digest(PROBE),order=ORDER,created=timestamp(),last_only=True,
                      train_only=True,validation=False,teacher_last=True))
        verify_lock()
        print(digest(LOCK),flush=True)
    elif action=="train":
        ds,kind,k=sys.argv[2:]
        run(ds,kind,int(k))
    else:
        assert action in ("series","verify")
        verify_lock()
        L.verify()
        for ds,kind,k in ORDER:
            if action=="series" and not L.run(ds,kind,k).exists():
                subprocess.run([sys.executable,"-B","-u","-m","scripts.contour_nested.train","train",ds,kind,str(k)],check=True)
            if action=="verify": audit(ds,kind,k,True)
            print(ds,kind,k,inspect(ds,kind,k)["seconds"],flush=True)


if __name__=="__main__": main()
