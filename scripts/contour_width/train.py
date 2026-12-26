"""Direct 160-epoch width baseline, with transfer and split provenance."""
from scripts.contour_factor import design as D
from scripts.contour_factor.design import (ROOT,RUNS,sys,np,torch,Path,yaml,hashlib,SEEDS,DATA,ROLES,signed,put,
                      read_json,digest,timestamp,profile_model,history,NC)
from scripts.train import SteelTrainer,progress,write_json,ultralytics
from scripts.status import METRIC
from scripts.trace_train import attach
from models.direct import MATCHED_WIDTH,uniform_detector
from models.steel import transfer_matching
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.torch_utils import init_seeds
from copy import deepcopy
import subprocess,os,platform

OUT=ROOT/"reports/contour_width"
DOC=OUT/"近预算缩宽对照.md"
PROBE=OUT/"profile.json"
LOCK=OUT/"training_lock.json"
PRE=ROOT/"weights/yolo11n.pt"
ORDER=[(ds,s) for ds in DATA for s in SEEDS]
EPOCHS=160


def folder(ds,s):
    assert (ds,s) in ORDER
    return RUNS/f"matched_{ds}_uniform_s{s}"


def receipt(ds,s):
    return OUT/f"{ds}_s{s}.json"


def recipe(ds,s):
    r=read_json(RUNS/f"{ds}_r0_s{s}/record.json")
    cfg=yaml.safe_load(D.R.STEEL.read_text("utf-8-sig"))
    assert r["spec"]["recipe"]==cfg and r["epochs"]==cfg["epochs"]==100
    assert cfg["patience"]==100 and not cfg["cache"] and cfg["batch"]==16 and cfg["val"]
    cfg.update(epochs=EPOCHS,patience=EPOCHS)
    return cfg


def source():
    d=read_json(ROOT/"evidence/baseline.json")
    assert digest(PRE)==d["weights"]["weights/yolo11n.pt"]
    paths=[PRE,DOC,Path(__file__),Path(D.__file__),Path(D.P.__file__),D.P.INDEX,D.P.PIXELS,
           D.P.FOLDS,D.R.STEEL,ROOT/"evidence/baseline.json",ROOT/"models/direct.py",ROOT/"models/steel.py",
           ROOT/"scripts/trace_train.py",ROOT/"scripts/train.py",ROOT/"scripts/subspace/diagnose.py",ROOT/"scripts/status.py"]
    u=ROOT/".venv/Lib/site-packages/ultralytics"
    paths.extend(u/f for f in ("engine/trainer.py","nn/tasks.py","nn/modules/head.py","data/base.py",
        "data/dataset.py","data/augment.py","models/yolo/detect/train.py","models/yolo/detect/val.py","utils/loss.py"))
    for ds in DATA:
        p=ROOT/"reports"/("contour_gc" if ds=="gc10" else "contour")
        paths.extend([p/"decision.json",p/"main/budget.json",p/"main/decision.json",p/"off/decision.json",
                      ROOT/f"configs/{ds}.yaml"])
        for s in SEEDS: paths.append(RUNS/f"{ds}_r0_s{s}/record.json")
    return signed(paths)


def copy_report(net,pre):
    info=transfer_matching(net,pre)
    a=net.state_dict()
    b=pre.state_dict()
    copied={k for k,v in a.items() if k in b and v.shape==b[k].shape}
    assert set(info["initialized"])==set(a)-copied
    assert len(copied)==info["loaded_tensors"] and all(torch.equal(a[k],b[k]) for k in copied)
    assert sum(t.numel() for k,t in net.named_parameters() if k in copied)==info["loaded_parameters"]
    assert 0<info["loaded_parameters"]<info["parameters"]
    return dict(parameters=info["parameters"],matched=info["loaded_parameters"],
                fraction=info["loaded_parameters"]/info["parameters"],tensors=info["loaded_tensors"],
                missing=sorted(info["initialized"]))


def probe():
    D.check_ready()
    assert not LOCK.exists() and not PROBE.exists() and not any(folder(*p).exists() for p in ORDER)
    assert MATCHED_WIDTH==26/128
    reports={}
    for ds in DATA:
        for part in D.PARTS[ds]: D.split(ds,part)
        reports[ds]={}
        for s in SEEDS: assert recipe(ds,s)==recipe("neu",42)
        p=ROOT/"reports"/("contour_gc" if ds=="gc10" else "contour")
        budget=read_json(p/"main/budget.json")
        ref=[max(item["total"][i] for item in budget.values()) for i in range(2)]
        table=[]
        for v in range(24,30):
            net=uniform_detector(NC[ds],v/128)
            n,m=profile_model(net)
            diffs=[100*(w/z-1.) for w,z in zip((n,m),ref,strict=True)]
            table.append(dict(width=v/128,parameters=n,ops=m,relative=diffs,max_diff=max(map(abs,diffs))))
        chosen=next(item for item in table if item["width"]==MATCHED_WIDTH)
        assert chosen["max_diff"]<5 and chosen==min(table,key=lambda v:v["max_diff"])
        init_seeds(42,deterministic=True)
        net=uniform_detector(NC[ds],MATCHED_WIDTH)
        parent=load_checkpoint(PRE,device="cpu",fuse=False)[0].float().eval()
        info=copy_report(net,parent)
        refnet=D.new_model(NC[ds],False)
        full=copy_report(refnet,parent)
        assert profile_model(refnet)==D.L.BASE[ds]
        assert chosen["parameters"]==info["parameters"]
        assert net.yaml["steel_architecture"]=="r1m" and net.model[-1].reg_max==16
        net.args=deepcopy(DEFAULT_CFG)
        net=net.cuda().train()
        imgs=[(ROOT/f"data/{ds}/images/train"/n,None,None) for n in D.init(ds,42)["fit"][:2]]
        x,y,_=next(D.read_images(ds,imgs,2))
        keep=y[:,:,3]>0
        batch=dict(img=x.cuda(),batch_idx=keep.nonzero()[:,0].float().cuda(),cls=y[keep][:,:1].cuda(),
                   bboxes=(y[keep][:,1:]/640).cuda())
        traces=[]
        for mixed in (False,True):
            net.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=mixed):
                loss=net(batch)[0].sum()
            loss.backward()
            gradients=[v.grad for v in net.parameters() if v.grad is not None]
            assert loss.isfinite() and gradients and all(z.isfinite().all() for z in gradients)
            traces.append(dict(bf16=mixed,loss=loss.item(),gradients=len(gradients)))
        reports[ds]=dict(analysis=table,chosen=chosen,reference=ref,initialization=info,original=full,probe=traces)
        print(ds,chosen,info["fraction"],full["fraction"],traces,flush=True)
    put(PROBE,dict(created=timestamp(),sources=source(),data=reports,optimizer_steps=0))


def lock():
    assert not LOCK.exists() and not any(folder(*p).exists() for p in ORDER)
    assert read_json(PROBE)["sources"]==source()
    put(LOCK,dict(created=timestamp(),files=source(),probe=digest(PROBE),order=ORDER,epochs=EPOCHS,
                 seeds=SEEDS,pretrained=digest(PRE),width=MATCHED_WIDTH,readout="ordinary_EMA",
                 teacher=False,selection="all_class_map",test_access=False,cr7_access=False))
    print(digest(LOCK),flush=True)


def verify_lock():
    D.check_ready()
    a=read_json(LOCK)
    assert a["files"]==source() and a["probe"]==digest(PROBE)
    assert a["order"]==[list(p) for p in ORDER] and a["epochs"]==EPOCHS
    return a


def profile(ds):
    assert read_json(LOCK)["probe"]==digest(PROBE)
    return read_json(PROBE)["data"][ds]


def cost(ds):
    a=profile(ds)["chosen"]
    return a["parameters"],a["ops"]


class WidthTrainer(SteelTrainer):
    def __init__(self,ds,cfg):
        self.ds=ds
        super().__init__("r1m","base",cfg)
    def _setup_train(self):
        super()._setup_train()
        assert self.model.yaml["steel_architecture"]=="r1m" and self.model.model[-1].nc==NC[self.ds]
        assert not self.resume and not self.scaler.is_enabled()
        assert self.epochs==EPOCHS and self.ema.updates==0
        assert len(self.train_loader)==D.SIZES[self.ds][0]//16
        for loader,part,n in zip((self.train_loader,self.test_loader),D.PARTS[self.ds],D.SIZES[self.ds],strict=True):
            assert len(loader.dataset)==n and loader.dataset.augment==(part=="train")
            assert all(Path(q).resolve().parent==self.save_dir/f"subset/images/{part}" for q in loader.dataset.im_files)
        a=profile(self.ds)["initialization"]
        t=read_json(self.save_dir/"transfer.json")
        assert t["parameters"]==a["parameters"] and t["loaded_parameters"]==a["matched"]
        assert t["loaded_tensors"]==a["tensors"] and sorted(t["initialized"])==a["missing"]
        self.observed=[];self.selection=None

    def preprocess_batch(self,batch):
        self.seen.extend(Path(x).name for x in batch["im_file"])
        self.boxes+=len(batch["bboxes"])
        for k in ("batch_idx","cls","bboxes"):
            self.labels.update(batch[k].contiguous().cpu().numpy().tobytes())
        return super().preprocess_batch(batch)

    def save_model(self):
        assert np.isfinite(self.fitness) and abs(float(self.metrics[METRIC])-self.fitness)<1e-7
        assert all(torch.isfinite(x).all() for x in self.ema.ema.state_dict().values() if x.is_floating_point())
        if self.best_fitness==self.fitness: self.selection=self.epoch+1
        self.observed.append(float(self.fitness))
        return super().save_model()


class CoilTrainer(D.P.UsePrivate,WidthTrainer): pass


def start(t):
    t.seen=[]
    t.boxes=0
    t.labels=hashlib.sha256()
    t.begin=t.ema.updates


def finish(t):
    assert set(t.seen)==t.permitted and len(t.seen)==len(t.permitted)
    assert t.boxes>0 and t.ema.updates>t.begin
    put(t.save_dir/f"coverage/epoch{t.epoch+1:03d}.json",
        dict(epoch=t.epoch+1,order=t.seen,labels=t.labels.hexdigest(),boxes=t.boxes,
             updates=t.ema.updates,steps=t.ema.updates-t.begin))


def spec(ds,s):
    return dict(dataset=ds,architecture="r1m",loss="base",seed=s,recipe=recipe(ds,s),
        width=MATCHED_WIDTH,lock=digest(LOCK),pretrained=digest(PRE))


def record(ds,s):
    p=folder(ds,s)
    t=read_json(p/"record.json")
    assert t["status"]=="completed" and t["spec"]==spec(ds,s)
    assert len(t["fitness"])==len(history(p))==t["epochs"]==EPOCHS
    assert t["selection"]==max((v,i+1) for i,v in enumerate(t["fitness"]))[1]
    for role in ROLES: assert digest(p/f"weights/{role}.pt")==t[role+"_sha256"]
    return t


def checked(ds,s):
    r=record(ds,s)
    z=read_json(receipt(ds,s))
    assert z["lock"]==digest(LOCK)
    for k,v in z["files"].items(): assert digest(folder(ds,s)/k)==v
    return r


def audit(ds,s,full=False):
    p=folder(ds,s)
    a=record(ds,s)
    if full: D.subset(ds,p,False)
    files=["record.json","membership.json","transfer.json","results.csv","args.yaml","subset/subset.yaml"]
    if ds=="gc10":files.append("subset/train.gray")
    meta=profile(ds)["initialization"]
    t=read_json(p/"transfer.json")
    assert t["parameters"]==meta["parameters"] and t["loaded_parameters"]==meta["matched"]
    assert t["loaded_tensors"]==meta["tensors"] and sorted(t["initialized"])==meta["missing"]
    members=set(read_json(p/"membership.json")["train"])
    assert members==set(D.L.table(ds))
    steps=0
    for j in range(1,EPOCHS+1):
        f=f"coverage/epoch{j:03d}.json"
        files.append(f);z=read_json(p/f)
        assert z["epoch"]==j and len(members)==len(z["order"]) and set(z["order"])==members
        assert z["boxes"]>0 and len(z["labels"])==64 and z["steps"]>0
        steps+=z["steps"]
        assert z["updates"]==steps
    assert steps==a["updates"]
    np.testing.assert_allclose([float(row[METRIC]) for row in history(p)],a["fitness"],rtol=0,atol=1.e-5)
    for role in ROLES:
        f=f"weights/{role}.pt"
        files.append(f)
        m,_=load_checkpoint(p/f,device="cpu",fuse=False)
        assert m.yaml["steel_architecture"]=="r1m" and m.model[-1].reg_max==16
        assert getattr(m.model[-1].dfl,"mode","base")=="base"
        assert profile_model(m)==cost(ds)
        assert all(torch.isfinite(v).all() for v in m.state_dict().values())
    put(receipt(ds,s),dict(files={f:digest(p/f) for f in files},steps=steps,seconds=a["seconds"],
                          selection=a["selection"],lock=digest(LOCK),profile=cost(ds)))
    print(timestamp(),ds,s,a["selection"],a["seconds"],steps,flush=True)


def run(ds,s):
    verify_lock()
    assert torch.cuda.is_bf16_supported() and ultralytics.__version__=="8.4.192"
    p=folder(ds,s)
    info=spec(ds,s)
    p.mkdir(parents=True,exist_ok=False)
    config=D.subset(ds,p,True)
    cfg=info["recipe"].copy()
    cfg.update(project=str(RUNS),name=p.name,exist_ok=True,data=str(config),model="yolo11n.yaml",
               seed=s,pretrained=str(PRE))
    r=dict(started=timestamp(),spec=info,status="running",pid=os.getpid(),torch=torch.__version__,
           ultralytics=ultralytics.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(0),
           cuda=torch.version.cuda)
    write_json(p/"record.json",r)
    try:
        t=(CoilTrainer if ds=="gc10" else WidthTrainer)(ds,cfg)
        assert t.save_dir.resolve()==p
        t.permitted=set(read_json(p/"membership.json")["train"])
        t.add_callback("on_model_save",progress)
        t.add_callback("on_train_epoch_start",start)
        t.add_callback("on_train_epoch_end",finish)
        attach(t)
        t.train()
        rows=history(p)
        assert len(rows)==len(t.observed)==EPOCHS
        assert t.observed[t.selection-1]==t.best_fitness==max(t.observed)
        r.update(status="completed",finished=timestamp(),selection=t.selection,epochs=EPOCHS,fitness=t.observed,
           seconds=float(rows[-1]["time"]),updates=t.ema.updates,
           best_sha256=digest(t.best),last_sha256=digest(t.last))
    except BaseException as exc:
        r.update(status="interrupted",error=repr(exc),stopped=timestamp())
        raise
    finally: write_json(p/"record.json",r)
    audit(ds,s)


if __name__=="__main__":
    assert __debug__ and Path.cwd()==ROOT and sys.dont_write_bytecode
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action=="probe": probe()
    elif action=="lock": lock();verify_lock()
    elif action=="train": run(sys.argv[2],int(sys.argv[3]))
    else:
        assert action in ("series","verify")
        verify_lock()
        for ds,s in ORDER:
            if action=="series" and not folder(ds,s).exists():
                subprocess.run([sys.executable,"-B","-u","-m","scripts.contour_width.train","train",ds,str(s)],check=True)
            if action=="verify": audit(ds,s,True)
            print(ds,s,checked(ds,s)["best_sha256"],flush=True)
