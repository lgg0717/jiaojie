"""Re-evaluate a completed development run and retain the exact detections for paired analyses."""

import argparse
import gzip
import json
from pathlib import Path

from scripts.train import ROOT, RUNS, digest, write_json
from scripts.support import SPLITS, source_id
from models.regression import ENCODED, map_distances
import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import TaskAlignedAssigner, make_anchors, bbox2dist
import yaml


def foreground_replay(preds, batch, mode, nc):
    """Re-run unmodified YOLO11 TAL on unaugmented FP32 predictions, before NMS."""
    decoded, raw = preds
    assert decoded.shape[1] == nc + 4
    strides = [8, 16, 32]
    points, steps = make_anchors(raw["feats"], strides)
    hw = batch["img"].shape[2:]
    count = decoded.shape[0]
    labels = torch.cat((batch["cls"], batch["bboxes"]), dim=-1)
    indices = batch["batch_idx"].view(-1).long()
    sizes = torch.bincount(indices, minlength=count).tolist()
    gt = torch.nn.utils.rnn.pad_sequence(labels.split(sizes), batch_first=True)
    gt_boxes = xywh2xyxy(gt[:, :, 1:] * gt.new_tensor([hw[1], hw[0], hw[1], hw[0]]))
    assigner = TaskAlignedAssigner(topk=10, num_classes=nc, alpha=0.5, beta=6, stride=strides)
    _, boxes, scores, fg, assigned = assigner(
        decoded[:, 4:].transpose(1, 2), xywh2xyxy(decoded[:, :4].transpose(1, 2)),
        points * steps, gt[:, :, :1], gt_boxes, gt_boxes.sum(-1, keepdim=True) > 0,
    )
    idx = fg.nonzero(as_tuple=True)
    pos_steps = steps[idx[1]]
    distances = bbox2dist(points[idx[1]], boxes[idx] / pos_steps)
    effective = distances
    if mode in ENCODED:
        compressed = map_distances(distances, mode, inverse=False)
        effective = torch.where(pos_steps == 16, compressed, distances)
    # Each row contains gt index, stride, quality weight, peak raw and encoded offsets,
    # and the minimum offset (TAL may expand the candidate pool for tiny boxes).
    values = torch.stack((idx[0], assigned[idx], pos_steps.flatten(), scores[idx].sum(-1),
                          distances.amax(-1), effective.amax(-1), distances.amin(-1)), -1)
    result = [[] for _ in range(count)]
    for image, *row in values.cpu().tolist():
        result[int(image)].append(row)
    return result


def native_targets(dataset, name, size):
    label = ROOT / "data" / dataset / "labels" / SPLITS[dataset] / (Path(name).stem + ".txt")
    rows = label.read_text("utf-8").splitlines() if label.exists() else []
    gt = np.array([list(map(float, row.split())) for row in rows if row.strip()]).reshape(-1, 5)
    return gt * [1, size[1], size[0], size[1], size[0]]


class CaptureValidator(DetectionValidator):
    def __init__(self, dataset, mode, **kwargs):
        super().__init__(**kwargs)
        self.dataset_id = dataset
        self.regression_mode = mode
        self.frames = []

    def preprocess(self, batch):
        self.current = super().preprocess(batch)
        if self.current["img"].dtype != torch.float32:
            raise ValueError("FP32 validation was requested")
        return self.current

    def postprocess(self, preds):
        self.assigned = foreground_replay(preds, self.current, self.regression_mode, self.nc)
        return super().postprocess(preds)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for i, det in enumerate(preds):
            target = self._prepare_batch(i, batch)
            path = Path(target["im_file"])
            if path.parent.resolve() != ROOT / "data" / self.dataset_id / "images" / SPLITS[self.dataset_id]:
                raise ValueError(f"Unexpected image path {path}")
            native = native_targets(self.dataset_id, path.name, target["ori_shape"])
            np.testing.assert_array_equal(native[:, 0], target["cls"].cpu().numpy())
            shaped = target["bboxes"].cpu().numpy()
            resized_wh = shaped[:, 2:] - shaped[:, :2]
            np.testing.assert_allclose(resized_wh / native[:, 3:],
                                       640 / max(target["ori_shape"]), rtol=0.005, atol=1e-6)
            ious = box_iou(target["bboxes"], det["bboxes"]).cpu().numpy()
            frame = {
                "name": path.name, "source": source_id(self.dataset_id, path.name),
                "size": list(target["ori_shape"]), "shape": list(target["imgsz"]),
                "targets": native.tolist(), "truth": shaped.tolist(),
                "classes": det["cls"].int().cpu().tolist(), "scores": det["conf"].cpu().tolist(),
                "boxes": det["bboxes"].cpu().tolist(), "ious": ious.tolist(), "tal": self.assigned[i],
            }
            self.frames.append(frame)


def evaluate(name):
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError(name)
    run = RUNS / name
    record = json.loads((run / "record.json").read_text("utf-8"))
    spec = record["spec"]
    dataset = spec["dataset"]
    weights = run / "weights" / "best.pt"
    if record["status"] != "completed" or record["best_sha256"] != digest(weights):
        raise ValueError(f"Not a verified final checkpoint in {name}")
    config = ROOT / "configs" / f"{dataset}.yaml"
    if digest(config) != spec["code_and_config"][config.relative_to(ROOT).as_posix()]:
        raise ValueError("Data config changed since training")
    cfg = yaml.safe_load(config.read_text("utf-8-sig"))
    if cfg["val"] != f"images/{SPLITS[dataset]}" or "test" in cfg:
        raise ValueError("Expected development split")
    args = dict(model=str(weights), data=str(config), mode="val", split="val", task="detect", imgsz=640,
                device="0", batch=8, rect=True, workers=0, plots=False, save_json=False, verbose=False,
                conf=0.001, iou=0.70, max_det=300, quantize=32, channels_last=False, augment=False)
    validator = CaptureValidator(dataset, spec["loss"], args=args, save_dir=run / "validation")
    validator(model=str(weights))
    frames = validator.frames
    assert len(frames) == len({frame["name"] for frame in frames}) == {"neu": 144, "gc10": 230}[dataset]
    assert sum(len(frame["targets"]) for frame in frames) == {"neu": 331, "gc10": 349}[dataset]
    names = [cfg["names"][i] for i in range(len(cfg["names"]))]
    saved = {
        "name": name, "dataset": dataset, "seed": spec["seed"], "names": names, "mode": spec["loss"],
        "sha256": record["best_sha256"], "arguments": args, "script_sha256": digest(Path(__file__)),
        "iou_thresholds": validator.iouv.tolist(), "frames": frames,
        "native_ap": validator.metrics.box.all_ap.tolist(),
    }
    output = run / "validation" / "predictions.json.gz"
    temp = output.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(saved, stream, separators=(",", ":"), allow_nan=False)
    temp.replace(output)
    from scripts.metrics import summarize
    report = summarize(saved)
    write_json(run / "validation" / "metrics.json", report)
    print(name, "mAP", report["groups"]["all"]["macro_ap"],
          "slender", report["groups"]["slender"]["weighted_ap"],
          "other", report["groups"]["other"]["weighted_ap"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    torch.set_num_threads(2)
    for experiment in parser.parse_args().runs:
        evaluate(experiment)
