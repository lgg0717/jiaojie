"""Training-only axial contrast supervision for slender steel defects.

The wrapper leaves the exported detector unchanged. It adds a relation loss on
intermediate features using only box geometry from the training batch.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F

class AxisContrast:
    """Wrap a detection criterion with a bounded, training-only axial relation loss."""
    def __init__(self, base, gain: float = 0.08, margin: float = 0.20):
        assert hasattr(base, "base") and hasattr(base, "teacher") and base.mode == "full"
        self.base = base
        self.gain = float(gain)
        self.margin = float(margin)
        self.axis_records = []

    @property
    def teacher(self):
        return self.base.teacher

    @property
    def mode(self):
        return self.base.mode

    @property
    def observations(self):
        return self.base.observations

    @property
    def example(self):
        return self.base.example

    @staticmethod
    def _sample(feature, points, height, width):
        # feature is CxHxW and points are Kx2 in image pixel x,y coordinates.
        gx = points[:, 0] / max(width - 1, 1) * 2.0 - 1.0
        gy = points[:, 1] / max(height - 1, 1) * 2.0 - 1.0
        grid = torch.stack((gx, gy), dim=-1).view(1, 1, -1, 2)
        value = F.grid_sample(feature.unsqueeze(0).float(), grid, mode="bilinear",
                              padding_mode="zeros", align_corners=True)
        return value[0, :, 0, :].transpose(0, 1)

    def axial_term(self, feats, batch):
        # P3 keeps enough spatial resolution for the narrow bands. The term is
        # evaluated in float32 and stays differentiable with respect to feats.
        feature = feats[0]
        bsz, _, fh, fw = feature.shape
        image_h, image_w = batch["img"].shape[-2:]
        scale_x = fw / float(image_w)
        scale_y = fh / float(image_h)
        boxes = batch["bboxes"].float()
        ids = batch["batch_idx"].long()
        if not len(boxes):
            return feature.sum() * 0.0, dict(count=0,positive=0.0,negative=0.0)
        boxes = boxes * boxes.new_tensor([image_w, image_h, image_w, image_h])
        losses = []
        pos_values = []
        neg_values = []
        for box, item in zip(boxes, ids, strict=True):
            x, y, w, h = box
            if not torch.isfinite(box).all() or min(float(w), float(h)) <= 1.0:
                continue
            long = torch.maximum(w, h)
            short = torch.minimum(w, h)
            if float(long) < 4.0 * float(short):
                continue
            cx, cy = x, y
            # Three points span the inner 70 percent of the long axis.
            t = box.new_tensor([-0.35, 0.0, 0.35])
            if float(w) >= float(h):
                pos = torch.stack((cx + t * w, cy.expand_as(t)), dim=1)
                gap = 0.25 * h
                neg = torch.cat((torch.stack((cx + t * w, (cy - 0.5*h - gap).expand_as(t)), 1),
                                 torch.stack((cx + t * w, (cy + 0.5*h + gap).expand_as(t)), 1)))
            else:
                pos = torch.stack((cx.expand_as(t), cy + t * h), dim=1)
                gap = 0.25 * w
                neg = torch.cat((torch.stack(((cx - 0.5*w - gap).expand_as(t), cy + t * h), 1),
                                 torch.stack(((cx + 0.5*w + gap).expand_as(t), cy + t * h), 1)))
            valid_pos = ((pos[:, 0] >= 0) & (pos[:, 0] <= image_w - 1) &
                         (pos[:, 1] >= 0) & (pos[:, 1] <= image_h - 1))
            valid_neg = ((neg[:, 0] >= 0) & (neg[:, 0] <= image_w - 1) &
                         (neg[:, 1] >= 0) & (neg[:, 1] <= image_h - 1))
            if valid_pos.sum() < 2 or valid_neg.sum() < 2:
                continue
            p = self._sample(feature[item], pos[valid_pos] * pos.new_tensor([scale_x, scale_y]), fh, fw)
            n = self._sample(feature[item], neg[valid_neg] * neg.new_tensor([scale_x, scale_y]), fh, fw)
            p = F.normalize(p, dim=1, eps=1e-6)
            n = F.normalize(n, dim=1, eps=1e-6)
            center = p[p.shape[0] // 2]
            ps = (p @ center).mean()
            ns = (n @ center).mean()
            losses.append((1.0 - ps) + F.relu(center.new_tensor(self.margin) + ns - ps))
            pos_values.append(ps.detach())
            neg_values.append(ns.detach())
        if not losses:
            return feature.sum() * 0.0, dict(count=0,positive=0.0,negative=0.0)
        value = torch.stack(losses).mean()
        return value, dict(count=len(losses),positive=float(torch.stack(pos_values).mean()),
                           negative=float(torch.stack(neg_values).mean()))

    def __call__(self, predictions, batch):
        native, items = self.base(predictions, batch)
        if not torch.is_grad_enabled():
            return native, items
        parsed = self.base.base.parse_output(predictions)
        term, stats = self.axial_term(parsed["feats"], batch)
        out = native.clone()
        out[0] = out[0] + self.gain * term * len(batch["img"])
        logged = dict(items)
        logged["axis_contrast"] = term.detach()
        self.axis_records.append(stats | {"loss": float(term.detach())})
        return out, logged

    def drain(self):
        data = self.base.drain()
        data["axis_contrast"] = tuple(self.axis_records)
        self.axis_records.clear()
        return data
