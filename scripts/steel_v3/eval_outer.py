"""Training-only outer-fold evaluation for the axis contrast screen."""
from __future__ import annotations
from pathlib import Path
import json, sys, hashlib
import numpy as np
import torch
import yaml
from ultralytics.nn.tasks import load_checkpoint
from models.contour.evidence import collect
from scripts.crossfit import samples
from scripts.contour_nested import layout as L, score
from scripts.crossfit.capture import checks, pixels

ROOT = L.ROOT
WINDOW = (16, 16, 656, 656)

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def model_path(arm, k):
    if arm == "axis":
        return ROOT / "runs" / f"nested_neu_axis_outer{k}" / "weights" / "last.pt"
    return ROOT / "runs" / f"nested_neu_student{k}" / "weights" / "last.pt"

@torch.inference_mode()
def arm_record(arm):
    frames = []
    for k in range(3):
        path = model_path(arm, k)
        assert path.is_file(), path
        net, ck = load_checkpoint(path, device="cuda:0", fuse=True)
        assert ck["training_only"] and ck["epoch"] == 59 and ck["nesting"] == ("neu", "student", k)
        net.float().eval()
        names = L.split("neu", "student", k)["held"]
        for start in range(0, len(names), 8):
            chunk = names[start:start + 8]
            image = pixels(chunk)
            raw = net(image)
            obs, dets = collect(image, raw, WINDOW)
            checks(obs, raw[0], dets)
            frames.extend(samples.evaluate([d.detach().cpu().numpy() for d in dets], samples.annotations(chunk))["frames"])
    frames.sort(key=lambda f: f["name"])
    assert len(frames) == len(L.table("neu")) == len({f["name"] for f in frames})
    return frames

def normalized_record(frames):
    names = samples.evaluate([], []) if False else None
    # The evaluator does not need a second source of names once frames are complete.
    return dict(dataset="neu", names=yaml.safe_load((ROOT/"configs/neu.yaml").read_text("utf-8-sig"))["names"],
                frames=frames, iou_thresholds=np.linspace(.50,.95,10,dtype=np.float32).tolist())

def main():
    torch.set_num_threads(2)
    out = ROOT / "reports" / "steel_v3" / "outer_eval.json"
    if out.exists():
        raise FileExistsError(out)
    names, counts, sizes = score.samples("neu")
    records = {}
    curves = {}
    for arm in ("base", "axis"):
        record = normalized_record(arm_record("axis" if arm == "axis" else "base"))
        summary, curve = score.evaluate(record, counts)
        records[arm] = summary
        curves[arm] = curve
    delta = score.difference(curves["axis"], curves["base"])
    result = dict(dataset="neu",arms=records,axis_minus_base=delta,
                  files={arm:[sha(model_path("axis" if arm=="axis" else "base",k)) for k in range(3)] for arm in ("base","axis")},
                  only_training=True,fold_source_sizes=sizes)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result["axis_minus_base"],ensure_ascii=False,indent=2),flush=True)

if __name__ == "__main__":
    main()
