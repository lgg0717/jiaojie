"""One approved run from the sequential training-only recovery protocol. No automatic queue."""
import argparse
import hashlib
import math
import os
import platform
import random
from pathlib import Path

from scripts.train import (ROOT, RUNS, SteelTrainer, torch, ultralytics, progress, digest, timestamp, write_json, yaml)
from scripts.status import read_json, history, METRIC
from scripts.guided_protocol import LOCK, PLAN, canonical, decision
from scripts.trace_train import attach
from models.guidance import GuidedLoss
import numpy as np
from ultralytics.nn.tasks import load_checkpoint


def state_hash(model):
    h = hashlib.sha256()
    for tensor in model.state_dict().values():
        h.update(tensor.contiguous().detach().cpu().numpy().tobytes())
    return h.hexdigest()


def teacher_for(ref, device):
    """Loading the already trained teacher must not advance the student's random streams."""
    path = ROOT / ref["teacher"]
    assert path.name == "last.pt" and digest(path) == ref["last"]
    py, npstate = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            teacher = load_checkpoint(path, device=device, fuse=False)[0].float().eval().requires_grad_(False)
    finally:
        random.setstate(py)
        np.random.set_state(npstate)
    assert teacher.yaml["steel_architecture"] == "r0" and teacher.model[-1].dfl.mode == "span"
    assert sum(p.numel() for p in teacher.parameters()) == ref["parameters"]
    return teacher


def capture_epoch(trainer):
    guided = trainer.model.criterion
    stats = guided.drain()
    assert stats["batches"] == len(trainer.train_loader)
    assert stats["positive"] == stats["p4"] + stats["p5"] and stats["q"] > 0
    assert all(math.isfinite(x) and x >= -1e-5 for x in stats.values())
    assert not guided.teacher.training and not any(p.grad is not None for p in guided.teacher.parameters())
    assert not isinstance(trainer.ema.ema.criterion, GuidedLoss)
    folder = trainer.save_dir / "guidance"
    folder.mkdir(exist_ok=True)
    epoch = trainer.epoch + 1
    write_json(folder / f"epoch{epoch:03d}.json", {"epoch": epoch, **stats})


class GuidedTrainer(SteelTrainer):
    def _setup_train(self):
        super()._setup_train()
        name = self.save_dir.name
        ds, _ = canonical(name)
        expected = read_json(LOCK)["references"][name]
        reference = RUNS / expected["dspan"]["run"]
        transfer = read_json(self.save_dir / "transfer.json")
        assert transfer == read_json(reference / "transfer.json")
        assert transfer["initial_state_sha256"] == expected["dspan"]["initial"]
        training, valid = self.train_loader.dataset, self.test_loader.dataset
        assert (len(training), len(valid), len(self.train_loader)) == (
            (1296, 144, 81) if ds == "neu" else (1840, 230, 115))
        for subset, split in ((training, "train"), (valid, "val" if ds == "neu" else "valid")):
            assert all(Path(x).parent.resolve() == ROOT / "data" / ds / "images" / split for x in subset.im_files)
        teacher = teacher_for(expected["fullspan"], self.device)
        assert teacher.names == self.model.names
        assert self.model.model[-1].f == [16, 13, 10] and teacher.model[-1].f == [16, 19, 22]
        assert type(self.ema.ema.criterion) is type(self.model.criterion)
        self.before = state_hash(teacher)
        self.model.criterion = GuidedLoss(self.model.criterion, teacher)
        assert sum(p.numel() for p in self.model.parameters()) == transfer["parameters"]
        assert set(self.model.state_dict()) == set(self.ema.ema.state_dict())
        print("Frozen teacher", expected["fullspan"]["teacher"], self.before, "same student init", flush=True)


def run(name, resume=False):
    torch.set_num_threads(2)
    assert torch.cuda.is_bf16_supported() and ultralytics.__version__ == "8.4.192"
    state = decision()
    if name != state["next_run"]:
        raise ValueError(f"Blocked by predeclared stop rule or run order: {state['outcome']}, next {state['next_run']}")
    lock = read_json(LOCK)
    ds, seed = canonical(name)
    refs = lock["references"][name]
    ref = read_json(RUNS / refs["dspan"]["run"] / "record.json")["spec"]
    teacher = read_json(RUNS / refs["fullspan"]["run"] / "record.json")["spec"]
    folder = RUNS / name
    data_path = ROOT / f"configs/{ds}.yaml"
    cfg = yaml.safe_load(data_path.read_text("utf-8-sig"))
    assert Path(cfg["path"]).resolve() == ROOT / "data" / ds and cfg["train"] == "images/train"
    assert cfg["val"] == ("images/val" if ds == "neu" else "images/valid") and "test" not in cfg
    pre = ROOT / "weights/yolo11n.pt"
    recipe = yaml.safe_load((ROOT / "configs/steel.yaml").read_text("utf-8-sig"))
    ledger = read_json(ROOT / "evidence/baseline.json")
    splits = {k: v["split_manifest_sha256"] for k, v in ledger["splits"].items() if k.startswith(ds + "_")}
    assert recipe["epochs"] == 100 and recipe["split"] == "val" and recipe == ref["recipe"] == teacher["recipe"]
    assert ref["splits"] == teacher["splits"] == splits
    assert digest(pre) == teacher["pretrained"] == ref["pretrained"] == ledger["weights"]["weights/yolo11n.pt"]
    for k, v in ref["code_and_config"].items():
        assert lock["files"][k] == v, k
    spec = dict(dataset=ds, architecture="direct", loss="span", seed=seed, recipe=recipe.copy(),
                pretrained=digest(pre), splits=splits, code_and_config=lock["files"], repair_lock=digest(LOCK),
                teacher_last_sha256=refs["fullspan"]["last"], training_only="P4/P5 class KL plus axis-gated DFL KL")
    path = folder / "record.json"
    if resume:
        meta = read_json(path)
        assert meta["spec"] == spec and meta["status"] != "completed"
        pt = folder / "weights/last.pt"
        assert pt.is_file()
        recipe["resume"] = str(pt)
        meta.setdefault("resumes", []).append(timestamp())
    else:
        folder.mkdir(exist_ok=False)
        meta = dict(spec=spec, started=timestamp(), python=platform.python_version(), ultralytics=ultralytics.__version__,
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    meta.update(status="running", pid=os.getpid())
    write_json(path, meta)
    recipe.update(project=str(RUNS), name=name, exist_ok=True, data=str(data_path),
                  model="yolo11n.yaml", pretrained=str(pre), seed=seed)
    try:
        trainer = GuidedTrainer("direct", "span", recipe, packed_gc10=(ds == "gc10"))
        assert trainer.save_dir.resolve() == folder
        trainer.add_callback("on_model_save", progress)
        trainer.add_callback("on_train_epoch_end", capture_epoch)
        attach(trainer)
        trainer.train()
        after = state_hash(trainer.model.criterion.teacher)
        assert after == trainer.before
        rows = history(folder)
        assert len(rows) == trainer.epochs == len(list((folder / "guidance").glob("epoch*.json"))) == 100
        assert abs(max(float(r[METRIC]) for r in rows) - trainer.best_fitness) <= 1e-5
        meta.update(status="completed", finished=timestamp(), epochs=len(rows), best_sha256=digest(trainer.best),
                    last_sha256=digest(trainer.last), best_fitness=float(trainer.best_fitness),
                    teacher_state_before=trainer.before, teacher_state_after=after)
    except BaseException as err:
        meta.update(status="interrupted", error=repr(err), stopped=timestamp())
        raise
    finally:
        write_json(path, meta)
    print(timestamp(), name, meta["status"], meta["best_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=PLAN)
    parser.add_argument("--resume", action="store_true")
    arg = parser.parse_args()
    run(arg.name, arg.resume)
