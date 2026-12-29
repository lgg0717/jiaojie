"""Train exactly one fixed-budget external detector. Keep failed attempts separate."""
from .base import *
from scripts.train import SteelTrainer, transfer_matching, write_json, progress, torch, ultralytics
from ultralytics.nn.tasks import DetectionModel
from models.steel_v3.external_light import light
import sys, time, platform, traceback, math


class ExternalTrainer(SteelTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        nc=self.data["nc"]
        arm=self.architecture
        assert weights is not None and not self.resume
        model=light(nc) if arm=="light" else DetectionModel(CFG[arm],nc=nc,verbose=False)
        assert not model.end2end and model.stride.tolist()==[8,16,32]
        assert (getattr(model.model[-1],"one2one_cv2",None) is not None)==(arm=="v26")
        transfer=transfer_matching(model,weights)
        assert transfer["loaded_parameters"]>0.6*transfer["parameters"]
        h=hashlib.sha256()
        for x in model.state_dict().values():
            h.update(x.contiguous().cpu().numpy().tobytes())
        transfer["initial_sha256"]=h.hexdigest()
        write_json(self.save_dir/"transfer.json",transfer)
        print("transfer",arm,transfer["loaded_parameters"],transfer["parameters"],flush=True)
        return model

    def _setup_train(self):
        super()._setup_train()
        assert self.batch_size==16 and self.epochs==100 and self.amp and self.args.amp=="bf16"
        assert not self.model.end2end
        ds="neu" if self.data["nc"]==6 else "gc10"
        for loader,part,count in zip((self.train_loader,self.test_loader),("train","val" if ds=="neu" else "valid"),COUNTS[ds]):
            paths=[Path(x).resolve() for x in loader.dataset.im_files]
            assert len(paths)==count and sorted(paths)==sorted((ROOT/"data"/ds/"images"/part).glob("*.jpg"))
        assert self.model.names==dict(enumerate(C.NAMES[ds]))


def one(ds,arm,seed):
    lock=check()
    assert splits(ds)==lock["split_checks"][ds]
    assert ultralytics.__version__==lock["ultralytics"] and torch.cuda.is_bf16_supported()
    if ds=="gc10":
        for j in JOBS:
            if j[0]=="neu":
                finished(*j)
    name=key(ds,arm,seed)
    assert not done(ds,arm,seed).exists()
    folder=WORK/"train"/name
    run=folder/f"try_{len(list(folder.glob('try_*')))+1:02d}"
    run.mkdir(parents=True)
    torch.set_num_threads(2)
    recipe=yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf8"))
    assert recipe["epochs"]==100 and recipe["split"]=="val"
    recipe.update(project=str(folder),name=run.name,data=str(ROOT/"configs"/(ds+".yaml")),exist_ok=True,
                  model=CFG[arm],pretrained=str(START[arm]),seed=seed)
    info=dict(job=[ds,arm,seed],protocol=C.sha(LOCK),run=B.rel(run),pid=os.getpid(),recipe=recipe,
              architecture=arm,packed=ds=="gc10" and lock["packed_gc10"],started=C.stamp(),gpu=torch.cuda.get_device_name(),
              python=platform.python_version(),torch=torch.__version__,ultralytics=ultralytics.__version__,cuda=torch.version.cuda)
    write_json(run/"start.json",info)
    start=time.perf_counter()
    print(C.stamp(),name,run.name,flush=True)
    try:
        trainer=ExternalTrainer(arm,"base",recipe,packed_gc10=info["packed"])
        assert trainer.save_dir.resolve()==run
        trainer.add_callback("on_model_save",progress)
        trainer.train()
        rows=B.read_csv(trainer.csv)
        assert [int(x["epoch"]) for x in rows]==list(range(1,101))
        assert all(math.isfinite(float(v)) for row in rows for v in row.values())
        vals=[float(x["metrics/mAP50-95(B)"]) for x in rows]
        assert abs(max(vals)-float(trainer.best_fitness))<1e-4
        info.update(finished=C.stamp(),seconds=time.perf_counter()-start,epochs=len(rows),csv_seconds=float(rows[-1]["time"]),
                    peak_bytes=torch.cuda.max_memory_allocated(),best_fitness=float(trainer.best_fitness),
                    best_epoch_csv=vals.index(max(vals))+1,
                    files=C.hashes([trainer.csv,trainer.best,trainer.last,run/"args.yaml",run/"start.json",run/"transfer.json"]))
        C.save(done(ds,arm,seed),info)
        print("COMPLETE",name,C.stamp(),flush=True)
    except BaseException:
        write_json(run/"interruption.json",dict(stopped=C.stamp(),detail=traceback.format_exc()))
        raise


if __name__=="__main__":
    one(sys.argv[1],sys.argv[2],int(sys.argv[3]))
