"""Train-time response transfer for the fixed D + Span detector. No teacher in the exported graph."""
import torch
import torch.nn.functional as F


def aligned_iou(a, b):
    """Aligned xyxy IoU. Linear in the number of selected anchors, including an empty batch."""
    intersection = (torch.minimum(a[..., 2:], b[..., 2:]) -
                    torch.maximum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - intersection
    return intersection / union.clamp_min(1e-7)


@torch.no_grad()
def axis_gains(student, teacher, gt):
    """Average the marginal IoU change from substituting x or y in both substitution orders."""
    tx_sy = torch.stack((teacher[..., 0], student[..., 1], teacher[..., 2], student[..., 3]), dim=-1)
    sx_ty = torch.stack((student[..., 0], teacher[..., 1], student[..., 2], teacher[..., 3]), dim=-1)
    total = aligned_iou(teacher, gt) - aligned_iou(student, gt)
    contrast = aligned_iou(tx_sy, gt) - aligned_iou(sx_ty, gt)
    return 0.5 * torch.stack((total + contrast, total - contrast), dim=-1)


def score_transfer(student, teacher):
    """Bernoulli KL(p_teacher || p_student) divided by teacher probability mass."""
    target = teacher.detach().float()
    logits = student.float()
    p = target.sigmoid()
    kl = F.softplus(logits) - F.softplus(target) - p * (logits - target)
    return kl.sum() / p.sum().clamp_min(1.0), p.sum().detach()


def side_transfer(student, teacher, quality, gains):
    """Rows are L,T,R,B logit vectors. Each axis gets its own detached, positive-only gain."""
    ls = student.float().log_softmax(-1)
    lt = teacher.detach().float().log_softmax(-1)
    side = (lt.exp() * (lt - ls)).sum(-1)
    axes = (side[..., :2] + side[..., 2:]) * 0.5
    q = quality.detach()
    return (q[..., None] * gains.detach().relu() * axes).sum() / q.sum().clamp_min(1.0)


FIELDS = ("score_kl", "axis_kl", "teacher_score_mass", "positive", "q", "positive_gain_q",
          "opposing", "slender", "slender_opposing", "slender_q", "slender_short_gain_q",
          "slender_long_gain_q", "p4", "p5")


class GuidedLoss:
    """Only installed on the training model after EMA creation. Supervision uses the original TAL."""
    def __init__(self, base, teacher):
        self.base = base
        self.teacher = teacher
        self.bbox_loss = base.bbox_loss
        self.stats = None
        self.batches = 0
        assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
        assert base.reg_max == 16 and base.mode == "span"
        assert teacher.model[-1].dfl.mode == "span" and teacher.model[-1].nc == base.nc
        assert teacher.model[-1].stride.tolist() == base.stride.tolist() == [8, 16, 32]

    @torch.no_grad()
    def positives(self, student, teacher, batch, anchors, stride):
        base = self.base
        labels = torch.cat((batch["batch_idx"].reshape(-1, 1), batch["cls"].reshape(-1, 1), batch["bboxes"]), 1)
        n, _, h, w = batch["img"].shape
        targets = base.preprocess(labels.to(base.device), n, scale_tensor=anchors.new_tensor([w, h, w, h]))
        classes, gt = targets.split((1, 4), dim=-1)
        teacher_boxes = base.bbox_decode(anchors, teacher["boxes"].transpose(1, 2).float()) * stride
        # Run TAL on all three levels before restricting to the affected two levels.
        _, boxes, scores, fg, _ = base.assigner(
            teacher["scores"].transpose(1, 2).float().sigmoid(), teacher_boxes,
            anchors * stride, classes, gt, gt.sum(-1, keepdim=True) > 0,
        )
        q = scores.float().sum(-1)
        idx = (fg.bool() & (stride[:, 0] >= 16)[None] & (q > 0)).nonzero(as_tuple=True)
        student_boxes = base.bbox_decode(anchors, student["boxes"].transpose(1, 2).float()) * stride
        truth = boxes[idx]
        gains = axis_gains(student_boxes[idx], teacher_boxes[idx], truth)
        return idx, q[idx], gains, truth[..., 2:] - truth[..., :2]

    def extra(self, student, teacher, batch, anchors, stride):
        assert student["scores"].shape == teacher["scores"].shape
        assert student["boxes"].shape == teacher["boxes"].shape
        h, w = student["feats"][0].shape[-2:]
        first = h * w
        assert first * 21 == student["scores"].shape[-1] * 16
        c, mass = score_transfer(student["scores"][:, :, first:], teacher["scores"][:, :, first:])
        idx, q, gains, size = self.positives(student, teacher, batch, anchors.float(), stride.float())
        pred = student["boxes"].transpose(1, 2)[idx].reshape(-1, 4, 16)
        target = teacher["boxes"].transpose(1, 2)[idx].reshape(-1, 4, 16)
        d = side_transfer(pred, target, q, gains)
        with torch.no_grad():
            short_x = size[:, 0] <= size[:, 1]
            thin = size.amax(-1) >= 4 * size.amin(-1)
            opp = gains.prod(-1) < 0
            sx, sy = gains.relu().unbind(-1)
            level = stride[idx[1], 0]
            values = torch.stack((c.detach(), d.detach(), mass, (q > 0).sum(), q.sum(),
                                  (gains.relu().sum(-1) * q).sum(), opp.sum(), thin.sum(), (opp & thin).sum(),
                                  (q * thin).sum(), (q * thin * torch.where(short_x, sx, sy)).sum(),
                                  (q * thin * torch.where(short_x, sy, sx)).sum(),
                                  (level == 16).sum(), (level == 32).sum())).double()
            if self.stats is None:
                self.stats = values
            else:
                self.stats.add_(values)
            self.batches += 1
        return c, d

    def drain(self):
        stats = dict(zip(FIELDS, self.stats.tolist(), strict=True))
        stats["batches"] = self.batches
        self.stats = None
        self.batches = 0
        return stats

    def __call__(self, preds, batch):
        if not torch.is_grad_enabled():
            return self.base(preds, batch)
        student = self.base.parse_output(preds)
        aux, loss, _ = self.base.get_assigned_targets_and_loss(student, batch)
        assert not self.teacher.training
        with torch.no_grad():
            teacher = self.base.parse_output(self.teacher(batch["img"]))
        with torch.autocast(device_type=batch["img"].device.type, enabled=False):
            c, d = self.extra(student, teacher, batch, *aux[-2:])
            gain = self.base.hyp
            loss = loss + torch.stack((loss.new_zeros(()), gain.cls * c, gain.dfl * d))
        return loss * student["boxes"].shape[0], dict(zip(self.base.loss_names, loss.detach(), strict=True))
