"""NEU recovery with invertible distance coordinates."""
import argparse
from pathlib import Path
import platform
import os
from scripts.train import SteelTrainer,progress,write_json,torch,ultralytics,yaml
from scripts.bandwidth.gate import (PASSES,LOCK,ROOT,RUNS,identity,now,read_json,digest,status,history,METRIC,
                                   bank,reference,arm)
from scripts.bandwidth.prepare import load_initial,state_hash,restored
from scripts.trace_train import attach
from models.transverse.loss import Transfer
from models.bandwidth.codec import make
from models.repay.mean import EpochMean
from scripts.transverse.initialize import pretrained
import random
import numpy as np
import hashlib


class ProjectionTrainer(SteelTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        assert not self.resume
        n=self.save_dir.name
        net,file,meta=restored(n,self.data["nc"])
        data=net.state_dict()
        assert net.yaml["steel_architecture"]==self.architecture
        assert state_hash(net)==meta["initial_state_sha256"]
        write_json(self.save_dir/"transfer.json",dict(parameters=meta["parameters"],ops=meta["ops"],
                   loaded_parameters=meta["parameters"],loaded_tensors=len(data),initialized=[],
                   initial_state_sha256=meta["initial_state_sha256"],parent=meta["parent"],
                   file_sha256=meta["file_sha256"],parent_sha256=meta["parent_sha256"],
                   base_hash=meta["base_hash"],design=meta["design"],codec_ops=digest(ROOT/"models/bandwidth/codec.py"),
                   compression=arm(n)["compression"],details=digest(file.parent/"summary.json")))
        return net

    def _setup_train(self):
        mode=self.loss_mode
        self.loss_mode="base"
        try:
            super()._setup_train()
        finally:
            self.loss_mode=mode
        for net in (self.model,self.ema.ema):
            net.criterion=make(net,mode)
        ver=arm(self.save_dir.name)
        self.transfer_mode=ver["objective"]
        self.readout=EpochMean()
        if getattr(self.model,"criterion",None) is None:
            self.model.criterion=self.model.init_criterion()
        ds,v,s=identity(self.save_dir.name)
        py,npstate=random.getstate(),np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[self.device]):
                teacher,path=pretrained(ds,s,ver["parent"],self.device)
        finally:
            random.setstate(py)
            np.random.set_state(npstate)
        self.origin=state_hash(teacher)
        self.model.criterion=Transfer(self.model.criterion,teacher,"full")
        assert not self.scaler.is_enabled()
        assert self.origin==load_initial(self.save_dir.name)[1]["parent_state"]
        assert self.model.names==teacher.names
        assert not isinstance(getattr(self.ema.ema,"criterion",None),Transfer)
        assert set(self.model.state_dict())==set(self.ema.ema.state_dict())
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in self.ema.ema.modules())
        ds,_,_=identity(self.save_dir.name)
        tr,va=self.train_loader.dataset,self.test_loader.dataset
        expected=(1296,144,81,5) if ds=="neu" else (1840,230,115,8)
        assert (len(tr),len(va),len(self.train_loader),len(self.test_loader))==expected
        for dataset,split in ((tr,"train"),(va,"val" if ds=="neu" else "valid")):
            assert all(Path(p).parent.resolve()==ROOT/"data"/ds/"images"/split for p in dataset.im_files)
        meta=read_json(self.save_dir/"transfer.json")
        assert state_hash(self.model)==meta["initial_state_sha256"]
        assert self.model.model[-1].f==[16,19,22] and self.ema.ema.model[-1].f==[16,19,22]
        assert all(not hasattr(m,"teacher") for m in self.model.modules())
        assert getattr(self.model.model[-1].dfl,"mode","base")==self.loss_mode
        assert self.train_loader.dataset.augment and self.epochs==60
        print(now(),"verified initial state",meta["initial_state_sha256"],"training",ds,flush=True)

    def optimizer_step(self):
        # BF16 has no numeric loss scaler. The base trainer clips and applies its usual SGD afterwards.
        assert not self.scaler.is_enabled()
        super().optimizer_step()
        self.readout.after(self.model)
        assert self.readout.steps==self.ema.updates

    def preprocess_batch(self,batch):
        self.primary.extend(Path(p).name for p in batch["im_file"])
        self.box_count+=len(batch["bboxes"])
        for k in ("batch_idx","cls","bboxes"):
            self.raw.update(batch[k].contiguous().cpu().numpy().tobytes())
        self.step+=1
        return super().preprocess_batch(batch)


def start(t):
    ds,_,s=identity(t.save_dir.name)
    t.readout.start(t.model,t.ema.ema)
    t.primary=[]
    t.step=t.box_count=0
    t.raw=hashlib.sha256()
    assert not t.model.criterion.observations


def finish(t):
    ref={Path(p).name for p in t.train_loader.dataset.im_files}
    assert len(t.primary)==len(ref) and set(t.primary)==ref and t.box_count>0
    assert t.step==len(t.train_loader)
    folder=t.save_dir/"coverage"
    folder.mkdir(exist_ok=True)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in t.ema.ema.modules())
    guide=t.model.criterion
    assert not guide.teacher.training and all(not p.requires_grad and p.grad is None for p in guide.teacher.parameters())
    assert not isinstance(getattr(t.ema.ema,"criterion",None),Transfer)
    if t.epoch+1 in (1,60):
        assert state_hash(guide.teacher)==t.origin
    snapshots=guide.drain()
    snapshots.update(t.readout.finish(t.ema.ema))
    assert len(snapshots["batches"])==t.step
    assert all(np.isfinite(snapshots[k]).all() for k in ("rows","batches","selected","patch"))
    snapshots["coded"]=guide.bbox_loss.capture()
    assert snapshots["coded"].shape==(len(snapshots["rows"]),10)
    assert np.isfinite(snapshots["coded"]).all()
    np.savez_compressed(folder/f"transfer{t.epoch+1:03d}.npz",**snapshots)
    write_json(folder/f"epoch{t.epoch+1:03d}.json",dict(epoch=t.epoch+1,sample_count=len(t.primary),sample_order=t.primary,
               training_targets=t.box_count,original_labels=t.raw.hexdigest(),objective=t.transfer_mode,batches=t.step,source=t.origin))


def train(name):
    assert torch.cuda.is_bf16_supported() and ultralytics.__version__=="8.4.192"
    torch.set_num_threads(2)
    assert status()["next_run"]==name
    ds,v,s=identity(name)
    source,meta=load_initial(name)
    lock=read_json(LOCK)
    arm=lock["spec"]["versions"][v]
    parent=reference(ds,arm["parent"],s)
    original=read_json(RUNS/parent/"record.json")
    assert original["status"]=="completed" and original["epochs"]==100
    cfg=ROOT/f"configs/{ds}.yaml"
    data=yaml.safe_load(cfg.read_text("utf-8-sig"))
    assert "test" not in data and data["train"]=="images/train" and data["val"]==("images/val" if ds=="neu" else "images/valid")
    assert Path(data["path"]).resolve()==ROOT/"data"/ds
    recipe=yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf-8-sig"))
    assert recipe==original["spec"]["recipe"]
    recipe.update(yaml.safe_load((ROOT/"configs/transfer.yaml").read_text("utf-8-sig")))
    assert recipe["epochs"]==60 and recipe["split"]=="val"
    arch="section"
    assert original["spec"]["loss"]=="base" and arm["loss"]==v and lock["spec"]["readout"]=="uniform_epoch"
    assert original["best_sha256"]==meta["parent_sha256"]
    spec=dict(dataset=ds,architecture=arch,loss=arm["loss"],seed=s,objective=arm["objective"],compression=arm["compression"],
              recipe=recipe.copy(),parent=parent,parent_best=meta["parent_sha256"],parent_epochs=100,
              splits=original["spec"]["splits"],pretrained=digest(source),code_and_config=lock["files"],
              readout="uniform_epoch",bandwidth_lock=digest(LOCK),initialization=digest(bank(name)/"summary.json"))
    target=RUNS/name
    target.mkdir(exist_ok=False)
    path=target/"record.json"
    record=dict(started=now(),spec=spec,python=platform.python_version(),ultralytics=ultralytics.__version__,
                torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),pid=os.getpid(),status="running")
    write_json(path,record)
    recipe.update(project=str(RUNS),name=name,exist_ok=True,data=str(cfg),model="yolo11n.yaml",pretrained=False,seed=s)
    try:
        t=ProjectionTrainer(arch,arm["loss"],recipe,packed_gc10=ds=="gc10")
        assert t.save_dir.resolve()==target
        t.add_callback("on_model_save",progress)
        t.add_callback("on_train_epoch_start",start)
        t.add_callback("on_train_epoch_end",finish)
        attach(t)
        t.train()
        h=history(target)
        assert len(h)==t.epochs==60==len(list((target/"coverage").glob("epoch*.json")))
        assert abs(max(float(r[METRIC]) for r in h)-t.best_fitness)<1e-5
        record.update(status="completed",finished=now(),epochs=60,best_fitness=float(t.best_fitness),
                      best_sha256=digest(t.best),last_sha256=digest(t.last))
    except BaseException as exc:
        record.update(status="interrupted",stopped=now(),error=repr(exc))
        raise
    finally:
        write_json(path,record)
    print(now(),name,record["status"],record["best_sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=PASSES)
    train(p.parse_args().name)
