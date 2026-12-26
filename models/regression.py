"""Matched YOLO11 distribution-regression experiments, with no changes to installed packages."""

import torch
from torch import nn
from ultralytics.nn.modules.block import DFL
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist, dist2bbox


WEIGHTED = ("boost", "fixed", "adaptive")
ENCODED = ("span", "free", "linear", "side")
MODES = (*WEIGHTED, *ENCODED, "shape")


def map_distances(distances, mode, *, inverse):
    """Map LTRB distances in grid units. Threshold uses the opposite span before quantization.

    For span mode, only L > max(15, 4*S) can change. The short span S is invariant,
    hence the same threshold can be recovered using predictions alone at inference.
    The two offsets on the changing axis keep their ratio.
    """
    if mode == "linear":
        return distances * (2.0 if inverse else 0.5)
    if mode == "side":
        # Centered intervals match Free exactly. Off-center, each side is mapped separately.
        return distances + (2.0 if inverse else -2.0 / 3.0) * (distances - 7.5).relu()
    extent = distances[..., :2] + distances[..., 2:]
    if mode == "span":
        # Stop the long-axis loss pulling in the short sides to increase its own range.
        pivot = (4.0 * extent.detach().flip(-1)).clamp_min(15.0)
    elif mode == "free":
        pivot = 15.0
    else:
        raise ValueError(mode)
    tail = (extent - pivot).relu() / extent.clamp_min(1.0)
    factor = 1.0 + (2.0 if inverse else -2.0 / 3.0) * tail
    return distances * torch.cat((factor, factor), -1)


def decode_middle(distances, mode):
    """Decode P4 only. For stride-aligned images P3/P4/P5 have 16:4:1 cells."""
    n = distances.shape[1] // 21
    fine, middle, coarse = distances.split((16 * n, 4 * n, n), dim=1)
    decoded = map_distances(middle.float(), mode, inverse=True)
    return torch.cat((fine, decoded.to(distances.dtype), coarse), dim=1)


class SpanProjection(DFL):
    """Preserve the actual frozen integral kernel, including its state-dict key."""

    def __init__(self, integral, mode):
        nn.Module.__init__(self)
        self.conv = integral.conv
        self.c1 = integral.c1
        self.mode = mode

    def forward(self, x):
        distances = super().forward(x).transpose(1, 2)
        return decode_middle(distances, self.mode).transpose(1, 2)


class SpanDetectionLoss(v8DetectionLoss):
    """TAL, CIoU and inference see decoded boxes. DFL learns the encoded offsets."""

    def __init__(self, model, mode):
        super().__init__(model)
        self.mode = mode

    def bbox_decode(self, anchor_points, pred_dist):
        distribution = pred_dist.unflatten(-1, (4, self.reg_max)).softmax(-1)
        distances = distribution.matmul(self.proj.to(pred_dist.dtype))
        return dist2bbox(decode_middle(distances, self.mode), anchor_points, xywh=False)


def edge_weights(target_xyxy, mode):
    """Original proposed DFL weights and the two matched weighting controls."""
    wh = (target_xyxy[:, 2:] - target_xyxy[:, :2]).float()
    short, long = wh.amin(1, keepdim=True), wh.amax(1, keepdim=True)
    slender = (short > 0) & (long >= 4 * short)
    if mode == "boost":
        weights = torch.full_like(wh, 1.5)
    elif mode == "fixed":
        weights = torch.where(wh == short, 1.25, 0.75)
    elif mode == "adaptive":
        sensitivity = (wh + 1).reciprocal()
        weights = 0.5 + 0.5 * sensitivity / sensitivity.mean(1, keepdim=True)
    else:
        raise ValueError(mode)
    return torch.where(slender, weights, 1.0).repeat(1, 2)


def shape_iou(predicted, target, scale=0.5):
    """Shape-IoU (Zhang & Zhang, arXiv:2312.17663), xyxy, target-conditioned weights."""
    size = predicted[:, 2:] - predicted[:, :2]
    gt_size = target[:, 2:] - target[:, :2]
    span = torch.maximum(predicted[:, 2:], target[:, 2:]) - torch.minimum(predicted[:, :2], target[:, :2])
    offset = (predicted[:, :2] + predicted[:, 2:] - target[:, :2] - target[:, 2:]) * 0.5
    powers = gt_size.clamp_min(1e-7).pow(scale)
    cross = 2 * powers.flip(-1) / powers.sum(-1, keepdim=True)
    distance = (offset.square() * cross).sum(-1) / (span.square().sum(-1) + 1e-7)
    relative = (size - gt_size).abs() / torch.maximum(size, gt_size).clamp_min(1e-7)
    shape = (1 - torch.exp(-cross * relative)).pow(4).sum(-1)
    overlap = bbox_iou(predicted, target, xywh=False)
    return overlap - (distance + 0.5 * shape).unsqueeze(-1)


class RegressionLoss(BboxLoss):
    def __init__(self, reg_max, mode):
        super().__init__(reg_max)
        self.mode = mode

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                target_scores_sum, fg_mask, imgsz, stride):
        index = fg_mask.nonzero(as_tuple=True)
        gt = target_bboxes[index].float()
        pred = pred_bboxes[index]
        weight = target_scores[index].sum(-1, keepdim=True)
        overlap = (shape_iou(pred.float(), gt) if self.mode == "shape"
                   else bbox_iou(pred, gt, xywh=False, CIoU=True))
        box_loss = ((1 - overlap) * weight).sum() / target_scores_sum
        # bbox2dist with reg_max would truncate the signal before it can be compressed.
        distances = bbox2dist(anchor_points[index[1]], gt)
        if self.mode in ENCODED:
            encoded = map_distances(distances, self.mode, inverse=False)
            distances = torch.where(stride[index[1]] == 16, encoded, distances)
        logits = pred_dist[index].reshape(-1, self.dfl_loss.reg_max)
        if self.mode in WEIGHTED:
            edges = self.dfl_loss(logits, distances.reshape(-1, 1)).reshape(-1, 4)
            dfl = (edges * edge_weights(gt, self.mode)).mean(-1, keepdim=True)
        else:
            dfl = self.dfl_loss(logits, distances)
        return box_loss, (dfl * weight).sum() / target_scores_sum


def make_criterion(model, mode):
    if mode not in MODES:
        raise ValueError(mode)
    head = model.model[-1]
    if head.reg_max != 16 or head.stride.tolist() != [8.0, 16.0, 32.0]:
        raise ValueError("Expected a three-scale, 16-bin YOLO11 detection head")
    if mode in ENCODED:
        head.dfl = SpanProjection(head.dfl, mode)
        criterion = SpanDetectionLoss(model, mode)
    else:
        criterion = model.init_criterion()
    criterion.bbox_loss = RegressionLoss(head.reg_max, mode).to(criterion.device)
    return criterion
