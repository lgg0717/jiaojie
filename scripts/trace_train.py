"""Observe the actual post-augmentation TAL positives at nine fixed epochs without changing gradients."""

from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.tal import bbox2dist

TRACE_EPOCHS = (1, 5, 20, 50, 80, 90, 91, 95, 100)
COLUMNS = ("batch", "item", "stride", "class", "quality", "anchor_x", "anchor_y",
           "left", "top", "right", "bottom", "pred_left", "pred_top", "pred_right", "pred_bottom")


class Positives:
    def __init__(self):
        self.batches = []

    @torch.no_grad()
    def __call__(self, module, args):
        _, pred, anchors, target, scores, _, mask, _, strides = args
        rows, cells = mask.nonzero(as_tuple=True)
        quality, cls = scores[rows, cells].float().max(-1)
        origin = anchors[cells].float()
        truth = bbox2dist(origin, target[rows, cells].float())
        forecast = bbox2dist(origin, pred[rows, cells].float())
        # Take detached copies only. All distances are in feature cells and precede DFL target clipping.
        keys = torch.stack((torch.full_like(quality, len(self.batches)), rows.float(), strides[cells, 0].float(),
                            torch.where(quality > 0, cls, -1).float(), quality), -1)
        batch = torch.cat((keys, origin, truth, forecast), -1).cpu().numpy()
        self.batches.append(batch)


def start(trainer):
    if trainer.epoch + 1 not in TRACE_EPOCHS:
        return
    model = trainer.model
    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    capture = Positives()
    hook = model.criterion.bbox_loss.register_forward_pre_hook(capture)
    trainer._positive_trace = (capture, hook)


def finish(trainer):
    epoch = trainer.epoch + 1
    if epoch not in TRACE_EPOCHS:
        return
    capture, hook = trainer._positive_trace
    hook.remove()
    del trainer._positive_trace
    if len(capture.batches) != len(trainer.train_loader):
        raise RuntimeError(f"Missing batches at epoch {epoch}")
    rows = np.concatenate(capture.batches, axis=0)
    assert rows.shape[1] == len(COLUMNS) and np.isfinite(rows).all()
    folder = Path(trainer.save_dir) / "assignment"
    folder.mkdir(exist_ok=True)
    path = folder / f"epoch{epoch:03d}.npz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, rows=rows, columns=COLUMNS, batches=len(capture.batches), epoch=epoch)
    temporary.replace(path)


def attach(trainer):
    trainer.add_callback("on_train_epoch_start", start)
    trainer.add_callback("on_train_epoch_end", finish)
