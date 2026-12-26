"""External regression-geometry comparator following Huang et al. (arXiv:2612.10162v1).

Only Eqs. (1)–(8), with unchanged stock task-aligned assignment. The existing
16-value frozen projection is kept in the checkpoint for matched initialization.
"""
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist, dist2bbox

GRID_FILE = Path(__file__).resolve().parents[1] / "configs" / "regression_grids.json"


def load_nodes(nc):
    dataset = {6: "neu", 10: "gc10"}[nc]
    data = json.loads(GRID_FILE.read_text("utf-8"))[dataset]["levels"]
    nodes = torch.tensor([data[k]["coords"] for k in ("8", "16", "32")], dtype=torch.float32)
    if nodes.shape != (3, 16) or not (nodes.diff(dim=-1) > 1e-6).all():
        raise ValueError("Invalid DFL grid")
    return nodes


def project(logits, nodes):
    """B x anchors x 4 x 16 to B x anchors x 4, using the grid for each stride."""
    p = logits.softmax(-1)
    n = p.shape[1] // 21
    layers = p.split((16 * n, 4 * n, n), dim=1)
    return torch.cat([part.matmul(nodes[level].to(p.dtype)) for level, part in enumerate(layers)], dim=1)


def neighbors(raw, nodes):
    target = torch.minimum(raw.clamp_min(0), nodes[:, -1:] - 0.01)
    right = torch.searchsorted(nodes.contiguous(), target.contiguous(), right=False).clamp(1, 15)
    left = right - 1
    hi, lo = nodes.gather(1, right), nodes.gather(1, left)
    wl = ((hi - target) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    return left, right, wl


def interpolated_loss(logits, raw, nodes):
    left, right, wl = neighbors(raw, nodes)
    logp = F.log_softmax(logits.reshape(-1, 4, 16), dim=-1)
    first = torch.gather(logp, 2, left.unsqueeze(-1)).squeeze(-1)
    second = torch.gather(logp, 2, right.unsqueeze(-1)).squeeze(-1)
    return -(first * wl + second * (1 - wl)).mean(-1, keepdim=True)


class GridBboxLoss(BboxLoss):
    def __init__(self, nodes):
        super().__init__(16)
        self.register_buffer("nodes", nodes)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                target_scores_sum, fg_mask, imgsz, stride):
        idx = fg_mask.nonzero(as_tuple=True)
        gt = target_bboxes[idx].float()
        weight = target_scores[idx].sum(-1, keepdim=True)
        overlap = bbox_iou(pred_bboxes[idx], gt, xywh=False, CIoU=True)
        box_loss = ((1 - overlap) * weight).sum() / target_scores_sum
        raw = bbox2dist(anchor_points[idx[1]], gt)
        step = stride[idx[1], 0]
        level = (step == 16).long() + 2 * (step == 32).long()
        per_box = interpolated_loss(pred_dist[idx], raw, self.nodes[level])
        return box_loss, (per_box * weight).sum() / target_scores_sum


class GridProjection(nn.Module):
    def __init__(self, integral, nodes):
        super().__init__()
        self.c1 = integral.c1
        self.conv = integral.conv
        self.register_buffer("nodes", nodes.clone())

    def forward(self, x):
        logits = x.transpose(1, 2).unflatten(-1, (4, 16))
        return project(logits, self.nodes).transpose(1, 2)


class GridCriterion(v8DetectionLoss):
    def bbox_decode(self, anchor_points, pred_dist):
        offsets = project(pred_dist.unflatten(-1, (4, 16)), self.bbox_loss.nodes)
        return dist2bbox(offsets, anchor_points, xywh=False)


def make_grid_criterion(model):
    head = model.model[-1]
    assert head.stride.tolist() == [8, 16, 32] and head.reg_max == 16
    nodes = load_nodes(head.nc).to(head.dfl.conv.weight.device)
    head.dfl = GridProjection(head.dfl, nodes)
    criterion = GridCriterion(model)
    criterion.bbox_loss = GridBboxLoss(nodes).to(criterion.device)
    return criterion
