"""Fit R0 on two disjoint training folds. No evaluation or checkpoint selection here."""
from copy import deepcopy
from pathlib import Path
import argparse
import os
import platform
import shutil
import subprocess
import sys

from scripts.crossfit import folds
from scripts.status import ROOT, RUNS, history, digest, read_json
from scripts.train import timestamp, write_json, SteelTrainer, torch, ultralytics, yaml
from ultralytics.nn.tasks import load_checkpoint


class NoValidation:
    dataset = ()

    def __len__(self):
        return 0

    def __iter__(self):
        raise RuntimeError("Fold optimization may not evaluate any images")


class FoldTrainer(SteelTrainer):
    def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
        if mode == "val":
            return NoValidation()
        assert mode == "train" and Path(dataset_path).resolve() == self.save_dir / "subset/images/train"
        loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
        d = loader.dataset
        assert {Path(x).resolve() for x in d.im_files} == self.permitted
        assert {Path(x["im_file"]).resolve() for x in d.labels} == self.permitted
        assert len(d) == len(self.permitted) and not d.cache
        assert all(Path(x).resolve().parent == self.save_dir / "subset/labels/train" for x in d.label_files)
        assert not any(Path(x).exists() for x in d.npy_files)
        return loader

    def preprocess_batch(self, batch):
        assert all(Path(p) in self.permitted for p in batch["im_file"])
        return super().preprocess_batch(batch)

    def save_metrics(self, metrics):
        # Do not serialize the placeholder validation zeros from BaseTrainer.
        super().save_metrics({k: v for k, v in metrics.items() if k.startswith(("train/", "lr/"))})

    def validate(self):
        assert self.epoch + 1 == self.epochs == 100 and not self.args.val
        return {}, None

    def save_model(self):
        assert self.epoch == 99 and self.fitness is None and self.best_fitness is None
        assert not self.last.exists() and not self.best.exists()
        model = deepcopy(self.ema.ema).cpu().half().eval().requires_grad_(False)
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        with self.last.open("xb") as f:
            torch.save(dict(model=model, epoch=self.epoch, train_args=vars(self.args),
                            version=ultralytics.__version__, updates=self.ema.updates,
                            date=timestamp(), training_only=True), f)
        return True

    def final_eval(self):
        assert self.last.is_file() and not self.best.exists() and self.epoch == 99


def directory(k):
    assert k in range(3)
    return RUNS / f"cf_neu_fold{k}"


def layout(k, table):
    train, held = [sorted(n for n, a in table.items() if (a["fold"] == k) == flag) for flag in (False, True)]
    assert len(train) == 864 and len(held) == 432
    for field in ("pixels", "cluster"):
        assert not {table[n][field] for n in train}.intersection(table[n][field] for n in held)
    return dict(train=train, held=held)


def subset(path, split, create):
    """Private physical copies so no fold shares label cache, .npy or Mosaic pools."""
    dest = path / "subset"
    for sub, ext in (("images/train", ".jpg"), ("labels/train", ".txt")):
        destdir = dest / sub
        if create:
            destdir.mkdir(parents=True, exist_ok=False)
        names = [Path(n).stem + ext for n in split["train"]]
        for name in names:
            src, dst = folds.BASE / sub / name, destdir / name
            if create:
                shutil.copyfile(src, dst)
            assert dst.resolve() == dst and digest(src) == digest(dst)
        assert sorted(x.name for x in destdir.iterdir()) == sorted(names)
    names = yaml.safe_load((ROOT/"configs/neu.yaml").read_text("utf-8-sig"))["names"]
    # The framework requires a val key. NoValidation stops its loader being created.
    config = dict(path=dest.as_posix(), train="images/train", val="images/train", names=names)
    source = dest/"subset.yaml"
    if create:
        with source.open("x", encoding="utf8") as f:
            yaml.safe_dump(config, f, sort_keys=False)
    assert yaml.safe_load(source.read_text("utf8")) == config
    return source


def settings(k, path, split, probe=False):
    c = folds.cfg()
    r = yaml.safe_load((ROOT / c["base"]).read_text("utf-8-sig"))
    assert r["epochs"] == c["epochs"] and not r["cache"]
    r.update(project=str(RUNS), name=path.name, exist_ok=True, data=str(subset(path, split, True)),
             model="yolo11n.yaml", pretrained=str(ROOT / c["source"]), seed=c["training_seeds"][k],
             val=False, save=False)
    if probe:
        r.update(workers=0, batch=2)
    return r


def progress(t):
    assert len(t.train_loader) == 54 and t.tloss.isfinite().all()
    print(timestamp(), t.save_dir.name, t.epoch + 1, t.tloss.detach().float().tolist(), flush=True)


def reviewed(k, table):
    path = directory(k)
    r = read_json(path / "record.json")
    assert r["status"] == "completed" and r["lock"] == digest(folds.LOCK) and r["fold"] == k
    split = layout(k, table)
    assert read_json(path / "membership.json") == split
    subset(path, split, False)
    assert not (path/"weights/best.pt").exists() and len(history(path)) == 100
    assert r["last"] == digest(path / "weights/last.pt") and r["spec"]["seed"] == 912 + k
    assert r["files"] == {f:digest(path / f) for f in
                          ("transfer.json", "results.csv", "membership.json", "args.yaml", "subset/subset.yaml")}
    return r


def run(k, probe=False):
    assert torch.cuda.is_bf16_supported() and ultralytics.__version__ == "8.4.192"
    torch.set_num_threads(2)
    table = folds.check() if probe else folds.verify()
    if not probe:
        for i in range(k):
            reviewed(i, table)
    split = layout(k, table)
    path = directory(k) if not probe else RUNS / ("cf_probe_" + str(os.getpid()))
    path.mkdir(parents=True, exist_ok=False)
    folds.put(path/"membership.json", split)
    cfg = settings(k, path, split, probe)
    meta = dict(lock=None if probe else digest(folds.LOCK), fold=k, spec=cfg.copy(),
                started=timestamp(), pid=os.getpid(), status="running", python=platform.python_version(),
                torch=torch.__version__, ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0),
                cuda=torch.version.cuda, training_only=True, code=folds.inputs() if probe else None)
    write_json(path/"record.json", meta)
    try:
        trainer = FoldTrainer("r0", "base", cfg)
        assert trainer.save_dir.resolve() == path and not trainer.resume and not trainer.args.val
        trainer.permitted = {path/"subset/images/train"/n for n in split["train"]}
        if probe:
            trainer._setup_train()
            batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
            res = []
            for mixed in (False, True):
                trainer.model.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=mixed):
                    loss = trainer.model(batch)[0].sum()
                loss.backward()
                grads = [p.grad for p in trainer.model.parameters() if p.grad is not None]
                assert loss.isfinite() and grads and all(g.isfinite().all() for g in grads)
                res.append(dict(bf16=mixed, loss=loss.item(), gradients=len(grads)))
            assert not trainer.last.exists() and len(trainer.test_loader) == 0
            meta.update(status="preflight", checks=res, finished=timestamp())
            print(path.name, res, flush=True)
        else:
            trainer.add_callback("on_train_epoch_end", progress)
            trainer.train()
            rows = history(path)
            assert len(rows) == 100 and not any("val/" in key for key in rows[0])
            model, ckpt = load_checkpoint(trainer.last, device="cpu", fuse=True)
            assert ckpt["training_only"] and ckpt["epoch"] == 99 and ckpt["updates"] > 0
            with torch.inference_mode():
                result = model(torch.zeros((1,3,640,640)))[0]
            assert result.shape == (1,10,8400) and result.isfinite().all()
            assert read_json(path/"transfer.json")["loaded_parameters"] == 2546000
            files = {f:digest(path / f) for f in
                     ("transfer.json", "results.csv", "membership.json", "args.yaml", "subset/subset.yaml")}
            meta.update(status="completed", last=digest(trainer.last), files=files, seconds=float(rows[-1]["time"]),
                        epochs=len(rows), updates=ckpt["updates"], finished=timestamp())
            print(timestamp(), path.name, meta["last"], flush=True)
    except BaseException as exc:
        meta.update(status="interrupted", error=repr(exc), stopped=timestamp())
        raise
    finally:
        write_json(path/"record.json", meta)


def main():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd() == ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe","train","series","verify"))
    parser.add_argument("fold", type=int, choices=range(3), default=0, nargs="?")
    args = parser.parse_args()
    if args.mode in ("probe", "train"):
        run(args.fold, args.mode == "probe")
    else:
        table = folds.verify()
        for k in range(3):
            if args.mode == "series" and not directory(k).exists():
                subprocess.run([sys.executable,"-B","-u","-m","scripts.crossfit.trial","train",str(k)], check=True)
            print(k, reviewed(k, table)["last"], flush=True)


if __name__ == "__main__":
    main()
