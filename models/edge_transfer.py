"""Project a trained full-width detector into the existing R1-P tensors.

The map is used only at initialisation. No module or hook is installed on
the deployed model. Each consumer sees statistics at its own input, including
post-residual, depthwise, max-pool and nearest-neighbour paths.
"""
from collections import defaultdict
from dataclasses import dataclass
import math

import torch
from torch import nn


def normalized(g):
    g = g.double()
    tr = g.trace()
    if not bool(torch.isfinite(tr)) or not bool(tr > 0):
        raise ValueError("Degenerate channel statistic")
    return (g + g.T) / (2 * tr)


def ridge(g):
    return g + torch.eye(len(g), dtype=g.dtype, device=g.device) * (g.trace() * 1e-4 / len(g))


def mixed(stats, mode):
    """Each term receives equal total energy, regardless of sample count."""
    if mode not in ("edge", "global"):
        raise ValueError(mode)
    full, contrast = stats
    a = normalized(full)
    return (a + normalized(contrast)) * .5 if mode == "edge" else a


def select(g, width):
    """Greedily maximise trace reduction after projection onto one more channel."""
    if width == len(g):
        return list(range(width))
    assert 0 < width < len(g)
    r = ridge(normalized(g)).clone()
    taken = []
    for _ in range(width):
        diag = r.diagonal()
        benefit = r.square().sum(0) / diag.clamp_min(1e-18)
        benefit[diag <= 1e-18] = -1
        j = int(benefit.argmax())
        assert float(benefit[j]) >= 0 and j not in taken
        taken.append(j)
        col = r[:, j].clone() / r[j, j].sqrt()
        r.addr_(col, col, alpha=-1)
        r[j, :] = 0
        r[:, j] = 0
    return sorted(taken)


def interpolation(g, keep):
    """For input X, X[:,keep] @ A approximates X. Keep retained channels exact."""
    if len(g) == len(keep):
        assert keep == list(range(len(g)))
        return torch.eye(len(g), dtype=g.dtype, device=g.device)
    s = ridge(g)
    result = torch.linalg.solve(s[keep][:, keep], s[keep])
    result[:, keep] = torch.eye(len(keep), dtype=g.dtype, device=g.device)
    return result


def residual(g, keep, a):
    """Relative squared error on a second Gram matrix, without storing activations."""
    h = normalized(g)
    v = 1 - 2 * (a * h[keep]).sum() + (a * (h[keep][:, keep] @ a)).sum()
    assert float(v) >= -1e-8 and math.isfinite(float(v))
    return max(0., float(v))


def edge_pairs(batch_id, boxes, windows, h, w):
    """Normalised xywh labels. Sample 7 cross-sections at both long sides.

    windows contains xyxy coordinates of real image support in [0, 1] per image.
    Invalid pairs receive zero weight. Never clip an exterior sample into the box.
    """
    assert boxes.ndim == 2 and boxes.shape[1] == 4 and h == w
    b = batch_id.reshape(-1).long()
    centers, wh = boxes.float().chunk(2, 1)
    horiz = wh[:, :1] >= wh[:, 1:]
    along = torch.cat((horiz, ~horiz), dim=1).float()
    across = 1 - along
    short = wh.min(1).values
    long = wh.max(1).values
    eligible = (short > 0) & (long >= 4 * short)
    # Separate samples by at least one feature cell where the short side allows it.
    d = torch.minimum(short / 2, (short / 4).clamp_min(.5 / h))
    line = torch.arange(-3, 4, device=boxes.device, dtype=torch.float32) / 8
    sites = centers[:, None] + (along * long[:, None])[:, None] * line[None, :, None]
    sites = sites[:, None].expand(-1, 2, -1, -1)
    sign = boxes.new_tensor([1., -1.], dtype=torch.float32)[None, :, None, None]
    delta = across[:, None, None] * sign
    inside = sites + delta * (short * .5 - d)[:, None, None, None]
    outside = sites + delta * (short * .5 + d)[:, None, None, None]
    lo, hi = windows[b].float().chunk(2, 1)
    lo, hi = lo[:, None, None] + .5 / w, hi[:, None, None] - .5 / w
    mask = eligible[:, None, None] & ((inside >= lo) & (inside <= hi) &
                                     (outside >= lo) & (outside <= hi)).all(-1)
    return (b, inside.flatten(1, 2), outside.flatten(1, 2), mask.flatten(1, 2))


def sample_points(x, image_id, points):
    """Sparse, bilinear, align_corners=False sampling, deterministic on backward (gather)."""
    n, c, h, w = x.shape
    xy = points * points.new_tensor([w, h]) - .5
    ij = xy.floor()
    fx, fy = (xy - ij).unbind(2)
    xi, yi = ij.long().unbind(2)
    f = x.permute(0, 2, 3, 1)
    def at(dx, dy):
        return f[image_id[:, None], (yi + dy).clamp(0, h - 1), (xi + dx).clamp(0, w - 1)].float()
    return torch.lerp(torch.lerp(at(0, 0), at(1, 0), fx[:, :, None]),
                      torch.lerp(at(0, 1), at(1, 1), fx[:, :, None]), fy[:, :, None])


def contrasts(x, pairs):
    i, a, b, mask = pairs
    points = torch.cat((a, b), dim=1)
    inside, outside = sample_points(x, i, points).chunk(2, 1)
    return (inside - outside) * mask[:, :, None]


def uniform_rows(x, grid=16):
    """One central cell per tile, independent of labels."""
    h, w = x.shape[-2:]
    assert h == w and h >= grid
    ids = ((2 * torch.arange(grid, device=x.device) + 1) * h) // (grid * 2)
    return x.permute(0, 2, 3, 1)[:, ids[:, None], ids].reshape(-1, x.shape[1]).float()


class Moments:
    """Collect full and edge Gram matrices, removing every hook on exit."""

    def __init__(self, layout):
        self.grams, self.handles, self.layout = {}, [], layout
        self.sizes = defaultdict(int)

    def begin(self, ids, boxes, windows):
        self.pairs = {}
        self.labels = ids, boxes, windows

    @torch.no_grad()
    def read(self, name, x):
        h, w = x.shape[-2:]
        if h not in self.pairs:
            self.pairs[h] = edge_pairs(*self.labels, h, w)
            self.sizes[h] += self.pairs[h][-1].sum()
        u = uniform_rows(x)
        v = contrasts(x, self.pairs[h]).reshape(-1, x.shape[1])
        vals = [z.T @ z for z in (u, v)]
        if name not in self.grams:
            self.grams[name] = [v.double() for v in vals]
        else:
            for s, v in zip(self.grams[name], vals):
                s.add_(v)

    def __enter__(self):
        for key, layer in self.layout.taps.items():
            self.handles.append(layer.register_forward_pre_hook(
                lambda _, inputs, k=key: self.read(k, inputs[0])))
        # Q,K never enter another convolution. Read the output after BN.
        self.handles.append(self.layout.attn.qkv.register_forward_hook(
            lambda _m, _i, out: self.read("qk", out)))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def result(self):
        assert set(self.grams) == set(self.layout.taps) | {"qk"}
        return {k: [v.cpu() for v in vs] for k, vs in self.grams.items()}


@dataclass(frozen=True)
class Set:
    tag: str
    full: int
    small: int


class Layout:
    """Couple all index sets across split, concatenation, skip and DW connections."""

    def __init__(self, source, target):
        self.groups, self.routes = {}, {}
        self.old = {n: m for n, m in source.named_modules() if isinstance(m, nn.Conv2d)}
        self.new = {n: m for n, m in target.named_modules() if isinstance(m, nn.Conv2d)}
        assert self.old.keys() == self.new.keys()
        self.qkv_path = "model.10.m.0.attn.qkv.conv"
        self.attn = source.model[10].m[0].attn
        assert (self.attn.num_heads, target.model[10].m[0].attn.num_heads) == (2, 1)
        assert all(m.add for model in (source, target) for m in model.modules()
                   if m.__class__.__name__ in ("Bottleneck", "PSABlock"))
        assert not source.model[9].add and not target.model[9].add
        self.route_net()
        assert set(self.routes) == self.new.keys(), set(self.new) ^ self.routes.keys()

    def group(self, label, full, small):
        assert label not in self.groups and full >= small > 0
        self.groups[label] = Set(label, full, small)
        return (self.groups[label],)

    def conv(self, key, xs, ys=None, splits=1):
        if key not in self.old:
            key += ".conv"
        assert key not in self.routes
        old, new = self.old[key], self.new[key]
        assert old.kernel_size == new.kernel_size and old.stride == new.stride
        if old.groups != 1:
            assert old.groups == old.in_channels == old.out_channels
            assert new.groups == new.in_channels == new.out_channels
            assert ys is None
            ys = xs
        if ys is None:
            assert old.out_channels % splits == new.out_channels % splits == 0
            ys = tuple(self.group(key + f"/{i}", old.out_channels // splits, new.out_channels // splits)[0]
                       for i in range(splits))
        for m, attr in ((old, "full"), (new, "small")):
            assert sum(getattr(s, attr) for s in xs) == m.in_channels, (key, xs)
            assert sum(getattr(s, attr) for s in ys) == m.out_channels, (key, ys)
        self.routes[key] = (xs, ys)
        return ys

    def bottle(self, name, xs):
        mid = self.conv(name + ".cv1", xs)
        return self.conv(name + ".cv2", mid, xs)

    def c3(self, idx, xs):
        name = "model." + str(idx)
        halves = self.conv(name + ".cv1", xs, splits=2)
        b = halves[1:]
        sub = name + ".m.0"
        if idx in (6, 8, 22):
            left = self.conv(sub + ".cv1", b)
            for i in range(2):
                left = self.bottle(sub + f".m.{i}", left)
            right = self.conv(sub + ".cv2", b)
            y = self.conv(sub + ".cv3", left + right)
        else:
            y = self.bottle(sub, b)
        return self.conv(name + ".cv2", halves + y)

    def psa(self, xs):
        name = "model.10"
        halves = self.conv(name + ".cv1", xs, splits=2)
        b = halves[1:]
        # 2 x (32 Q,32 K,64 V) -> 1 x (48 Q,48 K,96 V).
        # Q and K use the same retained indices per head; V must also match PE.
        k0, k1 = self.group("key0", 32, 24), self.group("key1", 32, 24)
        v0, v1 = self.group("value0", 64, 48), self.group("value1", 64, 48)
        attn = name + ".m.0.attn"
        self.conv(attn + ".qkv", b, k0 + k0 + v0 + k1 + k1 + v1)
        self.conv(attn + ".pe", v0 + v1)
        self.conv(attn + ".proj", v0 + v1, b)
        h = self.conv(name + ".m.0.ffn.0", b)
        self.conv(name + ".m.0.ffn.1", h, b)
        return self.conv(name + ".cv2", halves)

    def route_net(self):
        x = self.group("rgb", 3, 3)
        taps = {}
        for i in range(23):
            if i in (0, 1, 3, 5, 7, 17, 20):
                x = self.conv("model." + str(i), x)
            elif i in (2, 4, 6, 8, 13, 16, 19, 22):
                x = self.c3(i, x)
            elif i == 9:
                x = self.conv("model.9.cv2", self.conv("model.9.cv1", x) * 4)
            elif i == 10:
                x = self.psa(x)
            elif i in (12, 15, 18, 21):
                x = x + taps[{12: 6, 15: 4, 18: 13, 21: 10}[i]]
            else:
                assert i in (11, 14)
            taps[i] = x
        for i, layer in enumerate((16, 19, 22)):
            x = taps[layer]
            name = f"model.23.cv2.{i}"
            self.conv(name + ".2", self.conv(name + ".1", self.conv(name + ".0", x)))
            name = f"model.23.cv3.{i}"
            for part in (".0.0", ".0.1", ".1.0", ".1.1", ".2"):
                x = self.conv(name + part, x)
        self.conv("model.23.dfl.conv", self.group("bins", 16, 16))

    @property
    def taps(self):
        return {k: self.old[k] for k, (x, _) in self.routes.items()
                if any(g.full != g.small for g in x)}

    def indices(self, grams, mode):
        blocks = defaultdict(list)
        for key in self.taps:
            pos = 0
            for s in self.routes[key][0]:
                part = slice(pos, pos + s.full)
                if s.full != s.small:
                    blocks[s].append(mixed([g[part, part] for g in grams[key]], mode))
                pos += s.full
        for k in range(2):
            for start in (128*k, 128*k + 32):
                part = slice(start, start + 32)
                blocks[self.groups[f"key{k}"]].append(mixed([g[part, part] for g in grams["qk"]], mode))
        return {s.tag: select(sum(blocks[s]), s.small) if s.small < s.full else list(range(s.full))
                for s in self.groups.values()}

    def gather(self, segments, indices, reorder=False):
        out, offset = [], 0
        for s in segments:
            out += [i + offset for i in indices[s.tag]]
            offset += s.full
        if reorder:
            assert len(segments) == 6 and len(out) == 192
            # Original Q0 K0 V0 Q1 K1 V1 to student Q0 Q1 K0 K1 V0 V1.
            out = out[:24] + out[96:120] + out[24:48] + out[120:144] + out[48:96] + out[144:]
        return out

    @torch.no_grad()
    def project(self, source, target, grams, mode, hold=None):
        indices = self.indices(grams, mode)
        src = source.state_dict()
        dest = {}
        audit = {}
        for key, (xs, ys) in self.routes.items():
            inp = self.gather(xs, indices)
            out = self.gather(ys, indices, key == self.qkv_path)
            w = src[key + ".weight"][out].cpu().double()
            if self.old[key].groups != 1:
                assert inp == out and w.shape[1] == 1
            elif len(inp) < w.shape[1]:
                a = interpolation(mixed(grams[key], mode), inp)
                if hold is not None:
                    audit[key] = {k: residual(g, inp, a) for k, g in zip(("global", "edge"), hold[key])}
                w = torch.einsum("oihw,ji->ojhw", w, a)
            dest[key + ".weight"] = w.float().contiguous()
            if key + ".bias" in src:
                dest[key + ".bias"] = src[key + ".bias"][out].cpu().clone()
            bn = key.removesuffix(".conv") + ".bn."
            if bn + "weight" in src:
                for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                    v = src[bn + suffix]
                    dest[bn + suffix] = (v[out] if v.ndim else v).cpu().clone()
        assert dest.keys() == src.keys() == target.state_dict().keys(), src.keys() ^ dest.keys()
        assert all(torch.isfinite(t).all() for t in dest.values())
        target.load_state_dict(dest, strict=True)
        return {"mode": mode, "groups": indices, "local_holdout": audit,
                "mapped_parameters": sum(p.numel() for p in target.parameters()),
                "projected_consumers": len(audit)}
