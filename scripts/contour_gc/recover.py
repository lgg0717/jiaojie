"""Reproduce the compact, uniformly averaged student using only GC10 train and valid."""
from scripts.contour_gc import partition as part, protocol as p
from scripts.contour_gc.protocol import (ROOT,RUNS,OUT,REF,DOC,DATA,SEEDS,ROLES,Path,sys,history,read_json,
    digest,put,signed,np,yaml,hashlib,DETECTOR,REFERENCE)
from scripts.train import SteelTrainer,torch,ultralytics,write_json,progress,timestamp
from scripts.status import METRIC
from scripts.trace_train import attach
from scripts.transverse.initialize import compute,pretrained
from scripts.transverse.verify_events import examine
from scripts.guided_train import state_hash
from scripts.subspace.diagnose import profile_model
from models.transverse.loss import Transfer
from models.peer.network import new_model,verify_model
from models.repay.mean import EpochMean,check_mean
from ultralytics.nn.tasks import load_checkpoint
import os,random,subprocess,time,platform

BANK=RUNS/"contour_gc_initial"
PREP=OUT/"initial_lock.json"
LOCK=OUT/"recovery_lock.json"
STEEL=ROOT/"configs/steel.yaml"
TRANSFER=ROOT/"configs/transfer.yaml"
PILOT=RUNS/"section/pilot/gc10/record.json"


def work(s):
    assert s in SEEDS
    return RUNS/f"flat_gc10_recovery_s{s}"


def bank(s):
    assert s in SEEDS
    return BANK/f"s{s}"


def sources():
    deps=["scripts/contour_gc/protocol.py","scripts/contour_gc/partition.py","scripts/status.py","scripts/train.py",
          "scripts/trace_train.py","scripts/edge_init.py","scripts/guided_train.py","scripts/support.py",
          "scripts/subspace/diagnose.py","scripts/subspace/sample.py","scripts/peer/prepare.py",
          "scripts/section/sampling.py","scripts/transverse/initialize.py","scripts/transverse/verify_events.py",
          "scripts/retention/observe.py","models/steel.py","models/section/filters.py","models/peer/network.py",
          "models/regression.py","models/transverse/loss.py","models/transverse/projection.py","models/repay/mean.py",
          "models/exposure/average.py","evidence/baseline.json"]
    lib=ROOT/".venv/Lib/site-packages/ultralytics"
    files=[lib/q for q in ("data/base.py","data/dataset.py","data/augment.py","engine/trainer.py","utils/loss.py",
                           "utils/metrics.py","models/yolo/detect/train.py","models/yolo/detect/val.py","nn/modules/head.py")]
    for s in SEEDS:
        files.extend(RUNS/f"gc10_r0_s{s}"/q for q in ("record.json","validation/metrics.json","weights/best.pt"))
    return signed([Path(__file__),STEEL,TRANSFER,REF,DOC,DATA,PILOT,part.FOLDS,part.INDEX,part.PIXELS,
                   OUT/"fold_probe.json",*[ROOT/q for q in deps],*files])


def recipe(s):
    r=read_json(RUNS/f"gc10_r0_s{s}/record.json")
    spec=r["spec"]
    cfg=yaml.safe_load(STEEL.read_text("utf-8-sig"))
    assert r["status"]=="completed" and r["epochs"]==100 and spec["recipe"]==cfg and spec["seed"]==s
    assert spec["dataset"]=="gc10" and spec["loss"]=="base" and spec["architecture"]=="r0"
    assert spec["splits"]=={"gc10_"+k:v for k,v in read_json(REF)["splits"].items()}
    cfg.update(yaml.safe_load(TRANSFER.read_text("utf-8-sig")))
    assert cfg["epochs"]==60 and cfg["val"] and cfg["split"]=="val" and cfg["batch"]==16
    return cfg


def initial(s):
    folder=bank(s)
    r=read_json(folder/"summary.json")
    assert r["seed"]==s and r["initial_lock"]==digest(PREP) and r["file_sha256"]==digest(folder/"initial.pt")
    assert r["moments"]==digest(folder/"moments.npz") and r["parameters"]==DETECTOR[0] and r["ops"]+51200==DETECTOR[1]
    assert len(r["fit"])==192 and r["fit"]==read_json(PILOT)["fit"]
    assert r["parent"]==f"runs/gc10_r0_s{s}/weights/best.pt" and r["parent_sha256"]==digest(ROOT/r["parent"])
    return r


def restore(s):
    r=initial(s)
    net=new_model(10,True)
    net.load_state_dict(torch.load(bank(s)/"initial.pt",map_location="cpu",weights_only=True),strict=True)
    assert state_hash(net)==r["initial_state_sha256"] and verify_model(net,10,True)==r["parameters"]
    return net,r


def prepare(s):
    if (bank(s)/"summary.json").is_file(): return restore(s)[1]
    assert not LOCK.exists() and read_json(PREP)["files"]==sources()
    start=timestamp(); clock=time.perf_counter()
    # Convert the base graph first. SpanProjection is installed by SteelTrainer on both live and averaged nets.
    params,meta,stats=compute("gc10",s,dict(parent="r0",compression="depthwise",loss="base"))
    assert len(stats)==27 and meta["compact"] and meta["restoration_equal"]
    f=bank(s)
    f.mkdir(parents=True,exist_ok=False)
    with (f/"initial.pt").open("xb") as out: torch.save(params,out)
    with (f/"moments.npz").open("xb") as out:
        np.savez_compressed(out,**{k+"/full":v["full"].numpy() for k,v in stats.items()})
    meta.update(seed=s,initial_lock=digest(PREP),file_sha256=digest(f/"initial.pt"),moments=digest(f/"moments.npz"),
                started=start,finished=timestamp(),elapsed_s=time.perf_counter()-clock)
    put(f/"summary.json",meta)
    m,_=restore(s)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in params.items())
    print(timestamp(),s,meta["elapsed_s"],meta["initial_state_sha256"],flush=True)
    return meta


def lock_inputs():
    assert read_json(PREP)["files"]==sources()
    return signed([PREP,*[bank(s)/q for s in SEEDS for q in ("summary.json","initial.pt","moments.npz")]])


def verify_lock():
    r=read_json(LOCK)
    assert r["files"]==lock_inputs() and r["seeds"]==list(SEEDS) and r["spec"]==recipe(42)==recipe(43)==recipe(44)
    assert r["compression"]=="depthwise" and r["loss"]=="span" and r["objective"]=="full"
    assert r["readout"]=="uniform_epoch"
    return r


class Recovery(part.UsePrivate,SteelTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        assert not self.resume and self.data["nc"]==10 and self.architecture=="section"
        net,r=restore(self.args.seed)
        write_json(self.save_dir/"transfer.json",dict(parameters=r["parameters"],ops=DETECTOR[1],
             loaded_parameters=r["parameters"],loaded_tensors=len(net.state_dict()),initialized=[],
             initial_state_sha256=r["initial_state_sha256"],file_sha256=r["file_sha256"],parent=r["parent"],
             parent_sha256=r["parent_sha256"],details=digest(bank(self.args.seed)/"summary.json")))
        return net

    def _setup_train(self):
        super()._setup_train()
        self.readout=EpochMean()
        s=self.args.seed
        py=random.getstate(); nr=np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[self.device]):
                teacher,path=pretrained("gc10",s,"r0",self.device)
        finally:
            random.setstate(py)
            np.random.set_state(nr)
        self.origin=state_hash(teacher)
        self.model.criterion=Transfer(self.model.criterion,teacher,"full")
        init=initial(s)
        assert self.origin==init["parent_state"] and self.model.names==teacher.names
        assert not self.scaler.is_enabled() and not isinstance(getattr(self.ema.ema,"criterion",None),Transfer)
        assert self.model.model[-1].dfl.mode==self.ema.ema.model[-1].dfl.mode=="span"
        assert state_hash(self.model)==init["initial_state_sha256"] and state_hash(self.ema.ema)==state_hash(self.model)
        assert set(self.model.state_dict())==set(self.ema.ema.state_dict())
        assert not any(hasattr(m,"teacher") for m in self.model.modules())
        tr,va=self.train_loader.dataset,self.test_loader.dataset
        assert (len(tr),len(va),len(self.train_loader),len(self.test_loader))==(1840,230,115,8)
        assert tr.augment and not va.augment and self.epochs==60
        for d,partname in ((tr,"train"),(va,"valid")):
            assert all(Path(fn).resolve().parent==self.save_dir/f"subset/images/{partname}" for fn in d.im_files)
        self.selection=None
        self.measured=[]

    def optimizer_step(self):
        assert not self.scaler.is_enabled()
        super().optimizer_step()
        self.readout.after(self.model)
        assert self.readout.steps==self.ema.updates

    def preprocess_batch(self,batch):
        self.primary.extend(Path(fn).name for fn in batch["im_file"])
        self.box_count+=len(batch["bboxes"])
        for k in ("batch_idx","cls","bboxes"):
            self.label_hash.update(batch[k].contiguous().cpu().numpy().tobytes())
        return super().preprocess_batch(batch)

    def save_model(self):
        assert self.fitness is not None and np.isfinite(self.fitness)
        assert all(torch.isfinite(x).all() for x in self.ema.ema.state_dict().values() if x.is_floating_point())
        assert abs(float(self.metrics[METRIC])-self.fitness)<1e-7
        if self.best_fitness==self.fitness: self.selection=self.epoch+1
        self.measured.append(float(self.fitness))
        return super().save_model()


def start(t):
    t.readout.start(t.model,t.ema.ema)
    t.primary=[];t.box_count=0
    t.label_hash=hashlib.sha256()
    assert not t.model.criterion.observations


def finish(t):
    ref={Path(fn).name for fn in t.train_loader.dataset.im_files}
    assert len(t.primary)==len(ref)==1840 and set(t.primary)==ref and t.box_count>0
    folder=t.save_dir/"coverage"
    folder.mkdir(exist_ok=True)
    teacher=t.model.criterion.teacher
    assert not teacher.training and all(not x.requires_grad and x.grad is None for x in teacher.parameters())
    if t.epoch in (0,59): assert state_hash(teacher)==t.origin
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in t.ema.ema.modules())
    data=t.model.criterion.drain()
    data.update(t.readout.finish(t.ema.ema))
    m=check_mean(data)
    assert len(data["batches"])==115 and np.isfinite(data["rows"]).all() and np.isfinite(data["batches"]).all()
    with (folder/f"transfer{t.epoch+1:03d}.npz").open("xb") as f: np.savez_compressed(f,**data)
    put(folder/f"epoch{t.epoch+1:03d}.json",dict(epoch=t.epoch+1,sample_count=1840,sample_order=t.primary,
        training_targets=t.box_count,original_labels=t.label_hash.hexdigest(),objective="full",batches=115,
        source=t.origin,average=m))


def train(s):
    torch.set_num_threads(2)
    assert torch.cuda.is_bf16_supported() and ultralytics.__version__=="8.4.192"
    verify_lock()
    part.table(True)
    for j in SEEDS:
        if j>=s: break
        inspect(j)
    cfg=recipe(s)
    r=initial(s)
    spec=dict(dataset="gc10",architecture="section",seed=s,loss="span",compression="depthwise",
              objective="full",recipe=cfg.copy(),parent=f"gc10_r0_s{s}",parent_best=r["parent_sha256"],
              parent_epochs=100,splits={"gc10_"+k:v for k,v in read_json(REF)["splits"].items()},
              pretrained=r["file_sha256"],readout="uniform_epoch",lock=digest(LOCK),initialization=digest(bank(s)/"summary.json"))
    path=work(s)
    path.mkdir(parents=True,exist_ok=False)
    config=part.private(path,None,True,valid=True)
    meta=dict(started=timestamp(),spec=spec,status="running",pid=os.getpid(),torch=torch.__version__,
              ultralytics=ultralytics.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(0),
              cuda=torch.version.cuda)
    write_json(path/"record.json",meta)
    cfg.update(project=str(RUNS),name=path.name,exist_ok=True,data=str(config),model="yolo11n.yaml",pretrained=False,seed=s)
    try:
        t=Recovery("section","span",cfg)
        assert t.save_dir.resolve()==path
        t.add_callback("on_model_save",progress)
        t.add_callback("on_train_epoch_start",start)
        t.add_callback("on_train_epoch_end",finish)
        attach(t)
        t.train()
        rows=history(path)
        assert len(t.measured)==len(rows)==60 and t.selection is not None
        assert t.measured[t.selection-1]==t.best_fitness==max(t.measured)
        np.testing.assert_allclose([float(x[METRIC]) for x in rows],t.measured,rtol=0,atol=1e-5)
        meta.update(status="completed",finished=timestamp(),epochs=60,selection=t.selection,best_fitness=float(t.best_fitness),
                    fitness=t.measured,best_sha256=digest(t.best),last_sha256=digest(t.last),
                    seconds=float(rows[-1]["time"]),updates=t.readout.steps)
    except BaseException as exc:
        meta.update(status="interrupted",stopped=timestamp(),error=repr(exc))
        raise
    finally:
        write_json(path/"record.json",meta)
    audit(s)


def inspect(s):
    path=work(s)
    r=read_json(path/"record.json")
    assert r["status"]=="completed" and r["spec"]["lock"]==digest(LOCK) and r["spec"]["seed"]==s
    assert r["spec"]["parent_best"]==initial(s)["parent_sha256"] and r["spec"]["recipe"]==recipe(s)
    assert r["epochs"]==len(history(path))==60 and r["best_fitness"]==r["fitness"][r["selection"]-1]==max(r["fitness"])
    for role in ROLES: assert digest(path/f"weights/{role}.pt")==r[role+"_sha256"]
    a=read_json(OUT/f"student_s{s}.json")
    assert a["files"]["record.json"]==digest(path/"record.json") and a["lock"]==digest(LOCK)
    return r


def audit(s):
    path=work(s)
    r=read_json(path/"record.json")
    assert r["status"]=="completed" and r["spec"]["lock"]==digest(LOCK)
    check_files=["record.json","args.yaml","transfer.json","results.csv","membership.json","subset/subset.yaml","subset/train.gray"]
    members=set(part.membership(None)["train"])
    results=[]
    steps=0
    for e in range(1,61):
        f=f"coverage/epoch{e:03d}.json"
        g=f"coverage/transfer{e:03d}.npz"
        check_files.extend([f,g])
        a=read_json(path/f)
        assert a["sample_count"]==len(a["sample_order"])==1840 and set(a["sample_order"])==members
        assert a["source"]==initial(s)["parent_state"] and a["objective"]=="full"
        with np.load(path/g,allow_pickle=False) as z:
            m=check_mean(z)
            assert m==a["average"]
            steps+=m["mean_steps"]
            assert steps==int(z["cumulative_steps"])
            q=examine(z,"full")
            assert q["batches"]==115 and q["full"]==q["added"]
            results.append(dict(epoch=e,**q,**m))
    assert steps==r["updates"]
    for role in ROLES:
        f=path/f"weights/{role}.pt"
        check_files.append(f.relative_to(path).as_posix())
        m,ckpt=load_checkpoint(f,device="cpu",fuse=False)
        assert m.yaml["steel_architecture"]=="section" and m.model[-1].dfl.mode=="span"
        assert not any(hasattr(x,"teacher") for x in m.modules())
        assert not isinstance(getattr(m,"criterion",None),Transfer)
        n,ops=profile_model(m)
        assert (n,ops+51200)==DETECTOR and all(torch.isfinite(x).all() for x in m.state_dict().values())
    put(OUT/f"student_s{s}.json",dict(files={f:digest(path/f) for f in check_files},lock=digest(LOCK),
        events=results,selection=r["selection"],epochs=60,steps=steps,seconds=r["seconds"],profile=DETECTOR))
    print(timestamp(),s,inspect(s)["selection"],r["seconds"],steps,flush=True)


def main():
    assert sys.dont_write_bytecode and __debug__ and Path.cwd()==ROOT
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action=="plan":
        assert not PREP.exists() and not BANK.exists() and not any(work(s).exists() for s in SEEDS)
        assert recipe(42)==recipe(43)==recipe(44)
        part.table(True)
        p.baseline("best")
        put(PREP,dict(files=sources(),created=timestamp(),seeds=SEEDS,fit=192,projection="full",parent="r0_best"))
        print(digest(PREP),flush=True)
    elif action=="prepare":
        for s in SEEDS: prepare(s)
    elif action=="lock":
        assert not LOCK.exists() and not any(work(s).exists() for s in SEEDS)
        for s in SEEDS: restore(s)
        put(LOCK,dict(files=lock_inputs(),created=timestamp(),seeds=SEEDS,spec=recipe(42),objective="full",
                      loss="span",readout="uniform_epoch",compression="depthwise",selection="all_class_map"))
        verify_lock()
        print(digest(LOCK),flush=True)
    elif action=="train": train(int(sys.argv[2]))
    else:
        assert action in ("series","verify")
        verify_lock()
        for s in SEEDS:
            if action=="series" and not work(s).exists():
                subprocess.run([sys.executable,"-B","-u","-m","scripts.contour_gc.recover","train",str(s)],check=True)
            if action=="verify":
                part.private(work(s),None,False,valid=True)
                audit(s)
            print(s,inspect(s)["best_sha256"],flush=True)


if __name__=="__main__": main()
