"""Additional GC10 restoration from the identical projection, changing positive supervision only."""
from scripts.steel_v2 import common as C
from scripts.contour_nested import train as T,layout as L,initial
from scripts.contour_gc import recover as G,partition as P
from scripts.train import torch,ultralytics,write_json,timestamp,progress
from scripts.trace_train import attach
from scripts.status import METRIC,history
from models.steel_v2.rare import RareLoss
from models.regression import make_criterion
from models.repay.mean import check_mean
from scripts.transverse.verify_events import examine
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import DEFAULT_CFG
from copy import deepcopy
from pathlib import Path
import sys,os,numpy as np,platform

OUT=C.OUT/"rare"
DOC=C.OUT/"罕见形状恢复预设.md"
LOCK=OUT/"train_lock.json"
PROBE=OUT/"probe.json"
DS="gc10"
def path(mode,idx):
    assert (mode=="outer" and idx in range(3)) or (mode=="formal" and idx in C.SEEDS)
    return C.R/f"nested_gc10_rare_outer{idx}" if mode=="outer" else C.R/f"steel_v2_gc10_rare_s{idx}"

def prior(k):
    x=P.membership(k)["train"]
    classes=np.zeros((10,2),np.int64)
    for n in x:
        a=P.read_boxes(n)
        wh=a[:,3:]*[2048,1000]
        slender=wh.max(1)>=4*wh.min(1)
        np.add.at(classes,(a[:,0].astype(int),slender.astype(int)),1)
    assert classes[:,1].sum()==(561 if k is None else 374)
    boost=np.clip(np.sqrt((classes[:,0]+1)/(classes[:,1]+1))-1.,0,2)
    return dict(n=len(x),counts=classes.tolist(),strength=boost.tolist())

def diagnostics():
    summary={}
    for epoch in (1,5,20,50):
        a=[]
        for s in C.SEEDS:
            with np.load(G.work(s)/f"assignment/epoch{epoch:03d}.npz",allow_pickle=False) as f:
                assert f["columns"].tolist()[3:5]==["class","quality"]
                a.append(f["rows"])
        a=np.concatenate(a)
        wh=a[:,7:9]+a[:,9:11]
        z=wh.max(1)>=4*wh.min(1)
        c=a[:,3]
        summary[str(epoch)]={name:dict(n=t.sum(),mass=a[t,4].sum(dtype=float),mean=a[t,4].mean(dtype=float),
                  share=a[t,4].sum(dtype=float)/a[:,4].sum(dtype=float)) for name,t in
                  [("marker",z&(c==9)),("other_thin",z&(c>=0)&(c!=9)),("other_shape",(c>=0)&~z)]}
    return summary

def files():
    return C.hashes([Path(__file__),DOC,Path(C.__file__),G.LOCK,G.PREP,T.LOCK,initial.LOCK,L.MEM,P.FOLDS,
          Path(T.__file__),Path(G.__file__),Path(L.__file__),Path(P.__file__),C.ROOT/"models/steel_v2/rare.py",
          C.ROOT/"models/regression.py",C.ROOT/"models/transverse/loss.py",C.ROOT/"models/repay/mean.py",
          C.ROOT/"scripts/train.py",C.ROOT/"scripts/crossfit/trial.py",L.STEEL,L.TRANSFER,
          *[C.ROOT/".venv/Lib/site-packages/ultralytics"/x for x in ("utils/loss.py","utils/tal.py","engine/trainer.py")],
          *[G.work(s)/f"assignment/epoch{epoch:03d}.npz" for s in C.SEEDS for epoch in (1,5,20,50)],
          *[initial.path(DS,k)/"initial.pt" for k in range(3)],*[G.bank(s)/"initial.pt" for s in C.SEEDS],
          *[L.source(DS,k) for k in range(3)],*[C.R/f"gc10_r0_s{s}/weights/best.pt" for s in C.SEEDS]])

def probe(device):
    assert device in ("cpu","cuda:0")
    cost=prior(0)
    net,meta=initial.restore(DS,0)
    net.args=deepcopy(DEFAULT_CFG)
    net.train().to(device)
    criterion=make_criterion(net,"span")
    no=RareLoss(criterion,[0]*10)
    yes=RareLoss(criterion,cost["strength"])
    a=[(C.ROOT/f"data/gc10/images/train"/n,None,None) for n in meta["fit"][:2]]
    x,y,_=next(initial.read_images(DS,a,2))
    valid=y[:,:,3]>0
    batch=dict(img=x.to(device),batch_idx=valid.nonzero()[:,0].float().to(device),cls=y[valid][:,:1].to(device),
               bboxes=(y[valid][:,1:]/640).to(device))
    tests=[]
    for amp in ([False,True] if device!="cpu" else [False]):
        net.zero_grad(set_to_none=True)
        with torch.autocast(device_type=x.to(device).device.type,enabled=amp,dtype=torch.bfloat16):
            pred=net(x.to(device))
            det=criterion.parse_output(pred)
            v=criterion.get_assigned_targets_and_loss(det,batch)
            u=no.get_assigned_targets_and_loss(det,batch)
            w=yes.get_assigned_targets_and_loss(det,batch)
            for a,b,c in zip(v[0],u[0],w[0],strict=True):
                assert torch.equal(a,b) and torch.equal(b,c)
            torch.testing.assert_close(v[1],u[1],rtol=0,atol=0)
            void={k:(z if k=="img" else z[:0]) for k,z in batch.items()}
            empty=criterion.get_assigned_targets_and_loss(det,void)
            zero=yes.get_assigned_targets_and_loss(det,void)
            torch.testing.assert_close(empty[1],zero[1],rtol=0,atol=0)
        w[1].sum().backward()
        grad=[p.grad for p in net.parameters() if p.grad is not None]
        assert grad and all(g.isfinite().all() for g in grad)
        stats=yes.drain_cost()
        assert stats.shape==(2,11) and stats[1,0]==0
        tests.append(dict(amp=amp,base=v[1].detach().cpu().tolist(),modified=w[1].detach().cpu().tolist(),
                          no_cost_equal=True,empty_equal=True,gradients=len(grad),sums=stats))
    boxes=torch.tensor([[[0.,0.,100.,10.],[0.,0.,100.,10.],[0.,0.,26.,26.]]],device=device)
    yy=torch.zeros((1,3,10),device=device)
    yy[0,0,2]=.4;yy[0,1,9]=.4
    boost,_=yes.coefficients(boxes,yy,torch.tensor([[True,True,False]],device=device))
    assert boost[0,0]>1. and boost[0,1]==0 and boost[0,2]==0
    print(device,tests,flush=True)
    return tests

def lock():
    assert not PROBE.exists() and not LOCK.exists()
    assert not any(path("outer",k).exists() for k in range(3))
    T.verify_lock();G.verify_lock();P.table(True)
    stats={str(k):prior(k) for k in (0,1,2,None)}
    q=probe("cuda:0")
    C.save(PROBE,dict(tests=q,inputs=files(),prior=stats,diagnostics=diagnostics()))
    C.lock(LOCK,[C.ROOT/n for n in files()]+[PROBE],steps=60,train_only_outer=True,outer_seeds=[912,913,914],
           formal_seeds=C.SEEDS,allowed_prior="train fold only",max_extra=2.,shape_power=6)

def verify():
    z=C.load(LOCK)
    assert z["files"]=={**files(),**C.hashes([PROBE])} and C.load(PROBE)["inputs"]==files()
    return z

class Rarity:
    def _setup_train(self):
        super()._setup_train()
        key=self.fold if hasattr(self,"fold") else None
        assert self.model.criterion.mode=="full" and self.epochs==60
        a=C.load(PROBE)["prior"][str(key)]
        assert a==prior(key)
        assert not isinstance(self.ema.ema.criterion,RareLoss)
        m=self.model.criterion
        m.base=RareLoss(m.base,a["strength"])
        assert m.bbox_loss is m.base.bbox_loss

class Outer(Rarity,T.PrivateCoil):pass
class Formal(Rarity,G.Recovery):pass

def cost_end(t):
    a=t.model.criterion.base.drain_cost()
    assert len(a)==len(t.train_loader) and a.shape[1]==11 and np.isfinite(a).all()
    assert (a[:,9]<=2.00001).all() and (a[:,4]>=a[:,3]-.001).all() and a[:,8].sum()>a[:,7].sum()
    C.save_np(t.save_dir/f"coverage/cost{t.epoch+1:03d}.npz",stats=a)

def existing(mode,idx):
    return L.run(DS,"student",idx) if mode=="outer" else G.work(idx)

def inspect(mode,idx):
    p=path(mode,idx)
    r=C.load(p/"record.json")
    assert r["status"]=="completed" and r["lock"]==C.sha(LOCK) and r["epochs"]==len(history(p))==60
    assert r["mode"]==mode and r["index"]==idx
    assert r["last_sha256"]==C.sha(p/"weights/last.pt")
    if mode=="formal":
        assert r["best_sha256"]==C.sha(p/"weights/best.pt")
        assert r["best_fitness"]==max(r["fitness"])==r["fitness"][r["selection"]-1]
    else: assert not (p/"weights/best.pt").exists() and not r["spec"]["val"]
    return r

def audit(mode,idx):
    r=inspect(mode,idx)
    p=path(mode,idx);ref=existing(mode,idx)
    items=["membership.json","record.json","transfer.json","results.csv","subset/subset.yaml","subset/train.gray"]
    assert C.load(p/"membership.json")==C.load(ref/"membership.json")
    t=C.load(p/"transfer.json")
    assert t["initial_state_sha256"]==C.load(ref/"transfer.json")["initial_state_sha256"]
    assert t["initial_state_sha256"]==r["initial"]
    steps=0;same=[];observations=[]
    for e in range(1,61):
        a=f"coverage/epoch{e:03d}.json"
        b=f"coverage/transfer{e:03d}.npz"
        c=f"coverage/cost{e:03d}.npz"
        row=C.load(p/a)
        base=C.load(ref/a)
        keys=("primary","labels","training_boxes") if mode=="outer" else ("sample_order","original_labels","training_targets")
        same.append([row[key]==base[key] for key in keys])
        names=row[keys[0]]
        assert len(names)==len(set(names)) and sorted(names)==C.load(p/"membership.json")["train"]
        with np.load(p/b,allow_pickle=False) as z:
            mean=check_mean(z)
            stats=examine(z,"full")
            assert stats["full"]==stats["added"] and stats["batches"]==row["batches"]
            assert mean==row["mean" if mode=="outer" else "average"]
            steps+=mean["mean_steps"]
            assert int(z["cumulative_steps"])==steps
        with np.load(p/c,allow_pickle=False) as data:
            values=data["stats"]
            assert len(values)==stats["batches"] and values.shape[1]==11 and np.isfinite(values).all()
            summary=values.sum(0,dtype=np.float64)
            observations.append(dict(epoch=e,unweighted_mass=summary[3],weighted_mass=summary[4],
                 thin_residual_share=summary[7]/summary[3],new_thin_residual_share=summary[8]/summary[4],
                 max_extra=values[:,9].max(),examples=int(summary[2])))
        items.extend((a,b,c))
    assert steps==r["updates"]
    for role in (["last"] if mode=="outer" else ["best","last"]):
        f=f"weights/{role}.pt"
        net,ck=load_checkpoint(p/f,device="cpu",fuse=False)
        assert not any(hasattr(v,"teacher") for v in net.modules()) and net.model[-1].dfl.mode=="span"
        count,ops=T.profile_model(net)
        assert (count,ops+51200)==C.COMPACT[DS] and all(v.isfinite().all() for v in net.state_dict().values())
        if mode=="outer":assert ck["training_only"] and ck["epoch"]==59
        items.append(f)
    C.save(OUT/f"{mode}{idx}.json",dict(files=C.hashes([p/q for q in items]),lock=C.sha(LOCK),observations=observations,
        steps=steps,seconds=r["seconds"],same_inputs=np.sum(same,axis=0),columns=keys,matched=ref.name))
    print(p.name,r["seconds"],np.sum(same,axis=0),observations[-1],flush=True)

def run(mode,idx):
    verify()
    p=path(mode,idx)
    if p.exists():return audit(mode,idx)
    outer=mode=="outer"
    if outer:
        T.inspect(DS,"student",idx)
        t0=initial.check(DS,idx)["initial_state"]
    else:
        G.inspect(idx)
        t0=G.initial(idx)["initial_state_sha256"]
        permission=C.load(OUT/"formal_lock.json")
        C.check(permission["files"])
        assert permission["authorized_by_train_screen"] and list(C.SEEDS)==permission["seeds"]
    p.mkdir(exist_ok=False)
    config=L.subset(p,DS,"student",idx,True) if outer else P.private(p,None,True,valid=True)
    if outer:
        cfg=T.settings(DS,"student",idx,p,config)
    else:
        cfg=G.recipe(idx)
        cfg.update(project=str(C.R),name=p.name,exist_ok=True,data=str(config),model="yolo11n.yaml",pretrained=False,seed=idx)
    r=dict(mode=mode,index=idx,initial=t0,started=timestamp(),spec=cfg.copy(),lock=C.sha(LOCK),status="running",
          pid=os.getpid(),torch=torch.__version__,ultralytics=ultralytics.__version__,python=platform.python_version(),
          gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda)
    if not outer:r["formal_lock"]=C.sha(OUT/"formal_lock.json")
    write_json(p/"record.json",r)
    try:
        if outer:
            t=Outer(DS,"student",idx,cfg)
            t.permitted={p/"subset/images/train"/n for n in L.split(DS,"student",idx)["train"]}
            t.add_callback("on_train_epoch_start",T.start)
            t.add_callback("on_train_epoch_end",T.finish)
        else:
            t=Formal("section","span",cfg)
            t.add_callback("on_model_save",progress)
            t.add_callback("on_train_epoch_start",G.start)
            t.add_callback("on_train_epoch_end",G.finish)
            attach(t)
        t.add_callback("on_train_epoch_end",cost_end)
        assert t.save_dir.resolve()==p and not t.resume
        t.train()
        a=history(p)
        assert len(a)==t.epochs==60 and t.last.exists()
        if not outer:
            assert len(t.measured)==len(a) and t.measured[t.selection-1]==max(t.measured)==t.best_fitness
            np.testing.assert_allclose([float(x[METRIC]) for x in a],t.measured,atol=1e-5,rtol=0)
            r.update(selection=t.selection,best_fitness=float(t.best_fitness),best_sha256=C.sha(t.best),fitness=t.measured)
        r.update(status="completed",finished=timestamp(),epochs=60,last_sha256=C.sha(t.last),updates=t.readout.steps,
                 seconds=float(a[-1]["time"]))
    except BaseException as exc:
        r.update(status="interrupted",stopped=timestamp(),error=repr(exc))
        raise
    finally:write_json(p/"record.json",r)
    audit(mode,idx)

if __name__=="__main__":
    C.guard()
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action=="lock":lock()
    elif action=="cpu":probe("cpu")
    elif action=="audit":
        verify()
        for i in (range(3) if sys.argv[2]=="outer" else C.SEEDS):audit(sys.argv[2],i)
    else:
        assert action in ("outer","formal")
        run(action,int(sys.argv[2]))
