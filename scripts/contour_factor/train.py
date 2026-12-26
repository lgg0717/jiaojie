"""Factorial ablations. One process per matched recovery, no alternate epochs or seeds."""
from scripts.contour_factor import design as D
from scripts.contour_factor.design import (R,P,ROOT,RUNS,Path,sys,np,SEEDS,ROLES,ORDER,NC,history,OUT,LOCK,
         torch,timestamp,digest,read_json,put,hashlib,Transfer,state_hash,pretrained,profile_model)
from scripts.train import SteelTrainer,progress,write_json,ultralytics
from scripts.trace_train import attach
from scripts.status import METRIC
from ultralytics.nn.tasks import load_checkpoint
from models.repay.mean import EpochMean,check_mean
from scripts.transverse.verify_events import examine
import os,subprocess,random,platform


class Matched(SteelTrainer):
    def __init__(self,ds,c,cfg):
        self.ds,self.cell=ds,c
        super().__init__(D.arch(c),D.mode(c),cfg)

    def get_model(self,cfg=None,weights=None,verbose=True):
        assert self.data["nc"]==NC[self.ds] and not self.resume
        net,self.init=D.restore(self.ds,self.cell,self.args.seed)
        put(self.save_dir/"transfer.json",self.init)
        return net

    def _setup_train(self):
        super()._setup_train()
        self.readout=EpochMean()
        py=random.getstate(); nr=np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[self.device]):
                teacher,_=pretrained(self.ds,self.args.seed,"r0",self.device)
        finally:
            random.setstate(py)
            np.random.set_state(nr)
        self.origin=state_hash(teacher)
        assert self.origin==self.init["teacher_state"] and self.model.names==teacher.names
        criterion=self.model.init_criterion() if self.loss_mode=="base" else self.model.criterion
        self.model.criterion=Transfer(criterion,teacher,"full")
        assert not self.scaler.is_enabled() and not isinstance(getattr(self.ema.ema,"criterion",None),Transfer)
        for m in (self.model,self.ema.ema):
            assert getattr(m.model[-1].dfl,"mode","base")==self.loss_mode
            assert state_hash(m)==self.init["initial_state_sha256"]
            assert not any(hasattr(x,"teacher") for x in m.modules())
        tr,va=self.train_loader.dataset,self.test_loader.dataset
        assert (len(tr),len(va))==D.SIZES[self.ds] and len(self.train_loader)==len(tr)//16
        assert tr.augment and not va.augment and self.epochs==60
        for d,part in zip((tr,va),D.PARTS[self.ds],strict=True):
            assert all(Path(fn).resolve().parent==self.save_dir/f"subset/images/{part}" for fn in d.im_files)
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


class CoilMatched(P.UsePrivate,Matched): pass


def finish(t):
    size=D.SIZES[t.ds][0]
    ref={Path(fn).name for fn in t.train_loader.dataset.im_files}
    assert len(t.primary)==len(ref)==size and set(t.primary)==ref and t.box_count>0
    folder=t.save_dir/"coverage"
    folder.mkdir(exist_ok=True)
    teacher=t.model.criterion.teacher
    assert not teacher.training and all(not x.requires_grad and x.grad is None for x in teacher.parameters())
    if t.epoch in (0,59): assert state_hash(teacher)==t.origin
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in t.ema.ema.modules())
    data=t.model.criterion.drain()
    data.update(t.readout.finish(t.ema.ema))
    m=check_mean(data)
    assert len(data["batches"])==size//16 and np.isfinite(data["rows"]).all() and np.isfinite(data["batches"]).all()
    with (folder/f"transfer{t.epoch+1:03d}.npz").open("xb") as f: np.savez_compressed(f,**data)
    put(folder/f"epoch{t.epoch+1:03d}.json",dict(epoch=t.epoch+1,sample_count=size,sample_order=t.primary,
        training_targets=t.box_count,original_labels=t.label_hash.hexdigest(),objective="full",batches=size//16,
        source=t.origin,average=m))


def receipt(ds,c,s): return OUT/ds/(c+f"_s{s}.json")


def spec(ds,c,s):
    assert (ds,c,s) in ORDER
    i=D.init(ds,s)
    parent=read_json(RUNS/f"{ds}_r0_s{s}/record.json")
    return dict(dataset=ds,seed=s,cell=c,architecture=D.arch(c),loss=D.mode(c),objective="full",
        recipe=D.recipe(ds,s),parent=f"{ds}_r0_s{s}",parent_best=i["parent_sha256"],parent_epochs=100,
        initial=i["initial_state_sha256" if D.compact(c) else "parent_state"],splits=parent["spec"]["splits"],
        lock=digest(LOCK),readout="uniform_epoch",compression="depthwise" if D.compact(c) else "none")


def record(ds,c,s):
    p=D.path(ds,c,s)
    r=read_json(p/"record.json")
    assert r["status"]=="completed" and r["spec"]==spec(ds,c,s)
    assert len(history(p))==r["epochs"]==len(r["fitness"])==60
    assert r["best_fitness"]==max(r["fitness"])==r["fitness"][r["selection"]-1]
    assert r["selection"]==max((v,i+1) for i,v in enumerate(r["fitness"]))[1]
    assert all(digest(p/f"weights/{role}.pt")==r[role+"_sha256"] for role in ROLES)
    return r


def checked(ds,c,s):
    receipt_data=read_json(receipt(ds,c,s))
    assert receipt_data["lock"]==digest(LOCK)
    p=D.path(ds,c,s)
    for f in ("record.json","transfer.json","results.csv","weights/best.pt","weights/last.pt"):
        assert receipt_data["files"][f]==digest(p/f)
    return record(ds,c,s)


def audit(ds,c,s,full=False):
    p=D.path(ds,c,s)
    r=record(ds,c,s)
    if full: D.subset(ds,p,False)
    files=["record.json","args.yaml","transfer.json","results.csv","membership.json","subset/subset.yaml"]
    if ds=="gc10": files.append("subset/train.gray")
    members=set(read_json(p/"membership.json")["train"])
    assert members==set(D.L.table(ds))
    init=read_json(p/"transfer.json")
    assert init["initial_state_sha256"]==r["spec"]["initial"] and init["teacher_state"]==D.init(ds,s)["parent_state"]
    data=[]
    steps=0
    for e in range(1,61):
        f,g=f"coverage/epoch{e:03d}.json",f"coverage/transfer{e:03d}.npz"
        files.extend([f,g])
        a=read_json(p/f)
        assert a["sample_count"]==len(a["sample_order"])==len(members) and set(a["sample_order"])==members
        assert a["source"]==init["teacher_state"] and a["objective"]=="full" and a["epoch"]==e
        with np.load(p/g,allow_pickle=False) as z:
            avg=check_mean(z)
            assert avg==a["average"]
            steps+=avg["mean_steps"]
            assert steps==int(z["cumulative_steps"])
            q=examine(z,"full")
            assert q["batches"]==len(members)//16 and q["full"]==q["added"]
            data.append(dict(epoch=e,**q,**avg))
    assert steps==r["updates"]
    for role in ROLES:
        f=f"weights/{role}.pt"
        files.append(f)
        m,_=load_checkpoint(p/f,device="cpu",fuse=False)
        assert m.yaml["steel_architecture"]==D.arch(c) and getattr(m.model[-1].dfl,"mode","base")==D.mode(c)
        assert not any(hasattr(x,"teacher") for x in m.modules())
        assert not isinstance(getattr(m,"criterion",None),Transfer)
        n,ops=profile_model(m)
        assert (n,ops+(51200 if D.mode(c)=="span" else 0))==D.cost(ds,c)
        assert all(torch.isfinite(x).all() for x in m.state_dict().values())
    put(receipt(ds,c,s),dict(files={f:digest(p/f) for f in files},lock=digest(LOCK),events=data,
        selection=r["selection"],steps=steps,seconds=r["seconds"],profile=D.cost(ds,c)))
    print(timestamp(),ds,c,s,r["selection"],r["seconds"],steps,flush=True)


def compare_inputs():
    comparison={}
    for ds in D.DATA:
        for s in SEEDS:
            cells=D.CELLS if ds=="gc10" else D.NEW
            hashes={}
            for c in cells:
                if c!="compact_span": checked(ds,c,s)
                else: R.inspect(s)
                p=D.path(ds,c,s)
                rows=[read_json(p/f"coverage/epoch{e:03d}.json") for e in range(1,61)]
                hashes[c]=[(a["sample_order"],a["original_labels"],a["training_targets"]) for a in rows]
            ref=hashes["compact"]
            comparison[ds+f"_s{s}"]={c:dict(same_order=sum(x[0]==y[0] for x,y in zip(t,ref,strict=True)),
                                            same_labels=sum(x[1:]==y[1:] for x,y in zip(t,ref,strict=True))) for c,t in hashes.items()}
    put(OUT/"input_comparison.json",dict(lock=digest(LOCK),comparator="compact",epochs=60,results=comparison))
    print(comparison,flush=True)


def run(ds,c,s):
    D.verify()
    assert torch.cuda.is_bf16_supported() and ultralytics.__version__=="8.4.192"
    definition=spec(ds,c,s)
    cfg=definition["recipe"].copy()
    p=D.path(ds,c,s)
    p.mkdir(parents=True,exist_ok=False)
    config=D.subset(ds,p,True)
    r=dict(started=timestamp(),spec=definition,status="running",pid=os.getpid(),torch=torch.__version__,
        ultralytics=ultralytics.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda)
    write_json(p/"record.json",r)
    cfg.update(project=str(RUNS),name=p.name,exist_ok=True,data=str(config),model="yolo11n.yaml",pretrained=False,seed=s)
    try:
        t=(CoilMatched if ds=="gc10" else Matched)(ds,c,cfg)
        assert t.save_dir.resolve()==p
        t.add_callback("on_model_save",progress)
        t.add_callback("on_train_epoch_start",R.start)
        t.add_callback("on_train_epoch_end",finish)
        attach(t)
        t.train()
        rows=history(p)
        assert len(t.measured)==len(rows)==60 and t.selection is not None
        assert t.measured[t.selection-1]==t.best_fitness==max(t.measured)
        np.testing.assert_allclose([float(x[METRIC]) for x in rows],t.measured,rtol=0,atol=1e-5)
        r.update(status="completed",finished=timestamp(),epochs=60,selection=t.selection,best_fitness=float(t.best_fitness),
                 fitness=t.measured,best_sha256=digest(t.best),last_sha256=digest(t.last),
                 seconds=float(rows[-1]["time"]),updates=t.readout.steps)
    except BaseException as exc:
        r.update(status="interrupted",stopped=timestamp(),error=repr(exc))
        raise
    finally:
        write_json(p/"record.json",r)
    audit(ds,c,s)


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action=="train":
        ds,c,s=sys.argv[2:]
        run(ds,c,int(s))
    else:
        assert action in ("series","verify")
        D.verify()
        for ds,c,s in ORDER:
            if action=="series" and not D.path(ds,c,s).exists():
                subprocess.run([sys.executable,"-B","-u","-m","scripts.contour_factor.train","train",ds,c,str(s)],check=True)
            if action=="verify": audit(ds,c,s,True)
            print(ds,c,s,checked(ds,c,s)["best_sha256"],flush=True)
        compare_inputs()
