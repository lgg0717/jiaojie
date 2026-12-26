"""Run a single controlled development experiment locally, e.g. -m scripts.train neu r0 42."""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false",
                  YOLO_CONFIG_DIR=str(RUNS / ".ultralytics"))

import torch
import ultralytics
import yaml
from ultralytics.models.yolo.detect import DetectionTrainer

from models.steel import ARCHITECTURES, build_detector, transfer_matching


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class SteelTrainer(DetectionTrainer):
    def __init__(self, architecture, loss_mode, overrides, packed_gc10=False):
        self.architecture = architecture
        self.loss_mode = loss_mode
        self.planned_batch = overrides["batch"]
        self.packed_gc10 = packed_gc10
        super().__init__(overrides=overrides)

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode == "train" and self.packed_gc10:
            from scripts.gray_cache import create
            print("Using verified GC10 resized training pixels with the original Mosaic FIFO", flush=True)
            return create(self.args, img_path, batch, self.data)
        return super().build_dataset(img_path, mode, batch)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.architecture in ARCHITECTURES:
            model = build_detector(self.architecture, self.data["nc"])
        else:
            from models.direct import MATCHED_WIDTH, build_direct, uniform_detector
            if self.architecture == "r1m":
                model = uniform_detector(self.data["nc"], MATCHED_WIDTH)
            else:
                model = build_direct(self.architecture, self.data["nc"])
        if self.resume:
            if weights.yaml["steel_architecture"] != self.architecture:
                raise ValueError("Resume architecture mismatch")
            state = weights.float().state_dict()
            if self.loss_mode == "grid":
                from models.grid import load_nodes
                restored = state.pop("model.23.dfl.nodes")
                torch.testing.assert_close(restored.cpu(), load_nodes(self.data["nc"]), atol=1e-5, rtol=1e-3)
            model.load_state_dict(state, strict=True)
        else:
            transfer = transfer_matching(model, weights)
            initial = hashlib.sha256()
            for tensor in model.state_dict().values():
                initial.update(tensor.contiguous().cpu().numpy().tobytes())
            transfer["initial_state_sha256"] = initial.hexdigest()
            write_json(self.save_dir / "transfer.json", transfer)
            print("Pretrained parameters", transfer["loaded_parameters"], "/", transfer["parameters"], flush=True)
        return model

    def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
        # Avoid another four persistent processes for a 144/230-image validation set on Windows.
        workers, cache = self.args.workers, self.args.cache
        if mode == "val":
            self.args.workers = 0
            self.args.cache = "ram"
        try:
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        finally:
            self.args.workers, self.args.cache = workers, cache

    def _build_train_pipeline(self):
        if self.batch_size != self.planned_batch:
            raise RuntimeError("Automatic batch changes are excluded from paired runs")
        super()._build_train_pipeline()

    def _setup_train(self):
        super()._setup_train()
        if self.loss_mode == "grid":
            from models.grid import make_grid_criterion
            for model in (self.model, self.ema.ema):
                model.criterion = make_grid_criterion(model)
        elif self.loss_mode != "base":
            from models.regression import make_criterion
            for model in (self.model, self.ema.ema):
                model.criterion = make_criterion(model, self.loss_mode)
        print(timestamp(), "Training", self.save_dir.name, "on", self.device,
              "batches", len(self.train_loader), "validation", len(self.test_loader), flush=True)


def progress(trainer):
    print(timestamp(), trainer.save_dir.name, trainer.epoch + 1, "/", trainer.epochs,
          "fitness", round(trainer.fitness, 6), "best", round(trainer.best_fitness, 6),
          "peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("neu", "gc10"))
    parser.add_argument("variant")
    parser.add_argument("seed", type=int, choices=(42, 43, 44))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.variant in ARCHITECTURES:
        architecture, mode = args.variant, "base"
    elif args.variant == "grid":
        architecture, mode = "r2", "grid"
    elif args.variant == "fullspan":
        architecture, mode = "r0", "span"
    else:
        from models.direct import DIRECT, DIRECT_LOSSES
        from models.regression import MODES
        if args.variant in (*DIRECT, "r1m"):
            architecture, mode = args.variant, "base"
        elif args.variant in DIRECT_LOSSES:
            architecture, mode = "direct", DIRECT_LOSSES[args.variant]
        elif args.variant in MODES:
            architecture, mode = "r2", args.variant
        else:
            parser.error(f"Unknown variant {args.variant}")
    torch.set_num_threads(2)
    if not torch.cuda.is_bf16_supported() or ultralytics.__version__ != "8.4.192":
        raise RuntimeError("This protocol requires CUDA BF16 and Ultralytics 8.4.192")
    name = f"{args.dataset}_{args.variant}_s{args.seed}"
    run = RUNS / name
    config = ROOT / "configs" / "steel.yaml"
    data_path = ROOT / "configs" / f"{args.dataset}.yaml"
    data = yaml.safe_load(data_path.read_text("utf-8-sig"))
    split = "val" if args.dataset == "neu" else "valid"
    if (Path(data["path"]).resolve() != ROOT / "data" / args.dataset or
            data["train"] != "images/train" or data["val"] != f"images/{split}" or "test" in data):
        raise ValueError("Expected project development splits only")
    recipe = yaml.safe_load(config.read_text("utf-8-sig"))
    if recipe["split"] != "val":
        raise ValueError("Expected development validation")
    pretrained = ROOT / "weights" / "yolo11n.pt"
    ledger = json.loads((ROOT / "evidence" / "baseline.json").read_text("utf-8-sig"))
    if digest(pretrained) != ledger["weights"]["weights/yolo11n.pt"]:
        raise ValueError("Pretraining source hash mismatch")
    files = [config, data_path, Path(__file__), ROOT / "models" / "steel.py",
             ROOT / "scripts" / "trace_train.py"]
    if architecture not in ARCHITECTURES:
        files.append(ROOT / "models" / "direct.py")
    cache_checks = ROOT / "reports" / "gc10_cache_checks.json"
    index_path = RUNS / "cache" / "gc10_train_640.json"
    packed = args.dataset == "gc10" and cache_checks.is_file() and index_path.is_file()
    if packed:
        files.extend([ROOT / "scripts" / "gray_cache.py", ROOT / "scripts" / "pack_gc10.py",
                      cache_checks, index_path])
    if mode == "grid":
        grids = ROOT / "configs" / "regression_grids.json"
        training_digest = ledger["splits"][args.dataset + "_train"]["split_manifest_sha256"]
        assert json.loads(grids.read_text("utf-8"))[args.dataset]["train_sha256"] == training_digest
        files.extend([grids, ROOT / "models" / "grid.py", ROOT / "scripts" / "fit_grid.py"])
    elif mode != "base":
        files.append(ROOT / "models" / "regression.py")
    spec = {
        "dataset": args.dataset, "architecture": architecture, "loss": mode, "seed": args.seed,
        "recipe": recipe.copy(), "pretrained": digest(pretrained),
        "code_and_config": {p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        "splits": {k: v["split_manifest_sha256"] for k, v in ledger["splits"].items()
                   if k.startswith(args.dataset + "_")},
    }
    metadata_path = run / "record.json"
    if args.resume:
        meta = json.loads(metadata_path.read_text("utf-8"))
        if meta["spec"] != spec or meta["status"] == "completed":
            raise ValueError("Only an unfinished identical run can be resumed")
        checkpoint = run / "weights" / "last.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        recipe["resume"] = str(checkpoint)
        meta.setdefault("resumes", []).append(timestamp())
    else:
        run.mkdir(parents=True, exist_ok=False)
        for p in files:
            archived = RUNS / "sources" / spec["code_and_config"][p.relative_to(ROOT).as_posix()] / p.name
            if not archived.is_file():
                archived.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, archived)
            assert digest(archived) == archived.parent.name
        meta = {"spec": spec, "started": timestamp(), "python": platform.python_version(),
                "ultralytics": ultralytics.__version__, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    meta.update(status="running", pid=os.getpid())
    write_json(metadata_path, meta)
    recipe.update(project=str(RUNS), name=name, exist_ok=True, data=str(data_path),
                  model="yolo11n.yaml", pretrained=str(pretrained), seed=args.seed)
    try:
        trainer = SteelTrainer(architecture, mode, recipe, packed_gc10=packed)
        if trainer.save_dir.resolve() != run:
            raise RuntimeError("Output path mismatch")
        trainer.add_callback("on_model_save", progress)
        from scripts.trace_train import attach
        attach(trainer)
        trainer.train()
        with trainer.csv.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["epoch"]) for row in rows] != list(range(1, trainer.epochs + 1)):
            raise RuntimeError("Training history is incomplete")
        meta.update(status="completed", finished=timestamp(), epochs=len(rows),
                    best_sha256=digest(trainer.best), last_sha256=digest(trainer.last),
                    best_fitness=float(trainer.best_fitness))
    except BaseException as error:
        meta.update(status="interrupted", error=repr(error), stopped=timestamp())
        raise
    finally:
        write_json(metadata_path, meta)
    print(timestamp(), name, "complete", meta["best_sha256"], flush=True)


if __name__ == "__main__":
    main()
