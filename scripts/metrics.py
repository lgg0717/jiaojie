"""Prediction replay for grouped AP, localization, assignment, and paired comparisons."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECALL_GRID = np.linspace(0, 1, 101)
DOMINANT = {"neu": "scratches", "gc10": "welding_line"}


def load_run(name):
    with gzip.open(ROOT / "runs" / name / "validation" / "predictions.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


def groups(frame):
    """Use original annotation units, including boxes exactly at the AR=4 cutoff."""
    wh = np.asarray(frame["targets"]).reshape(-1, 5)[:, 3:]
    short, long = wh.min(1), wh.max(1)
    slender = long >= 4 * short
    long_p4 = long * (40 / max(frame["size"]))
    short_p4 = short * (40 / max(frame["size"]))
    threshold = np.maximum(15, 4 * short_p4)
    encoded = long_p4 - (2 / 3) * np.maximum(long_p4 - threshold, 0)
    rescued = slender & (long_p4 > 29.98) & (encoded <= 29.98)
    return {
        "all": np.ones(len(wh), dtype=bool), "slender": slender, "other": ~slender,
        "horizontal": slender & (wh[:, 0] > wh[:, 1]), "vertical": slender & (wh[:, 0] < wh[:, 1]),
        "rescued": rescued, "remaining": slender & ~rescued,
    }


def match(frame, include, thresholds):
    """Return the matched GT index, -1 for a false positive and -2 for an ignored match."""
    thresholds = np.asarray(thresholds, dtype=np.float32)
    scores = np.asarray(frame["scores"], dtype=np.float32)
    assert (np.diff(scores) <= 0).all()
    result = np.full((len(scores), len(thresholds)), -1, dtype=np.int32)
    if not len(include) or not len(scores):
        return result
    gt_classes = np.asarray(frame["targets"])[:, 0]
    overlaps = np.asarray(frame["ious"], dtype=np.float32)
    overlaps = overlaps * (gt_classes[:, None] == np.asarray(frame["classes"])[None, :])
    assigned = np.zeros((len(include), len(thresholds)), dtype=bool)
    for pred in np.flatnonzero((overlaps >= thresholds.min()).any(0)):
        iou = overlaps[:, pred, None]
        eligible = (iou >= thresholds) & ~assigned
        rank = np.where(eligible, iou + 2.0 * include[:, None], -1.0)
        best = rank.argmax(0)
        columns = np.flatnonzero(eligible.any(0))
        rows = best[columns]
        assigned[rows, columns] = True
        result[pred, columns] = np.where(include[rows], rows, -2)
    return result


def pool(run, group, frames=None):
    """Preserve image indices for the paired bootstrap, including background-only images."""
    frames = run["frames"] if frames is None else frames
    counts = np.zeros((len(frames), len(run["names"])), dtype=np.int32)
    scores, classes, images, status = [], [], [], []
    for i, frame in enumerate(frames):
        mask = groups(frame)[group]
        gt_cls = np.asarray(frame["targets"]).reshape(-1, 5)[:, 0].astype(int)
        counts[i] = np.bincount(gt_cls[mask], minlength=counts.shape[1])
        scores.extend(frame["scores"])
        classes.extend(frame["classes"])
        images.extend([i] * len(frame["scores"]))
        status.append(match(frame, mask, run["iou_thresholds"]))
    confidence = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-confidence)
    return counts, np.asarray(images, dtype=int)[order], np.asarray(classes, dtype=int)[order], \
        confidence[order], np.concatenate(status)[order]


def integrate(correct, total):
    if not len(correct) or not total:
        return 0.0
    tp = np.cumsum(correct)
    rec = tp / total
    precision = tp / np.arange(1, len(tp) + 1)
    recall = np.concatenate(([0.], rec, [rec[-1], 1.]))
    envelope = np.maximum.accumulate(np.concatenate(([1.], precision, [0., 0.]))[::-1])[::-1]
    return float(np.trapezoid(np.interp(RECALL_GRID, recall, envelope), RECALL_GRID))


def aggregate(ap, counts, tp25, names):
    present = counts > 0
    per_class = {}
    for i, name in enumerate(names):
        if not present[i]:
            per_class[name] = {"n": 0, "ap": None, "ap50": None, "ap75": None, "r50": None}
            continue
        per_class[name] = {"n": int(counts[i]), "ap": float(ap[i].mean()), "ap50": float(ap[i, 0]),
                           "ap75": float(ap[i, 5]), "r50": float(tp25[i] / counts[i])}
    if not present.any():
        return {"n": 0, "classes": per_class, "weighted_ap": None, "macro_ap": None}
    weighted = np.average(ap, axis=0, weights=counts)
    macro = ap[present].mean(0)
    return {
        "n": int(counts.sum()), "classes": per_class,
        "weighted_ap": float(weighted.mean()), "weighted_ap50": float(weighted[0]),
        "weighted_ap75": float(weighted[5]), "macro_ap": float(macro.mean()),
        "macro_ap50": float(macro[0]), "macro_ap75": float(macro[5]),
        "r50": float(tp25.sum() / counts.sum()), "tp_at_025": int(tp25.sum()),
    }


def group_metrics(run, group, frames=None):
    counts, _, classes, confidence, status = pool(run, group, frames)
    totals = counts.sum(0)
    ap = np.zeros((len(totals), status.shape[1]))
    tp25 = np.zeros_like(totals)
    for i, count in enumerate(totals):
        selected = classes == i
        matched = status[selected]
        tp25[i] = ((matched[:, 0] >= 0) & (confidence[selected] >= 0.25)).sum()
        for j, column in enumerate(matched.T):
            ap[i, j] = integrate(column[column != -2] >= 0, count)
    metrics = aggregate(ap, totals, tp25, run["names"])
    if group == "slender":
        keep = np.array([name != DOMINANT[run["dataset"]] for name in run["names"]])
        metrics["without_dominant"] = aggregate(ap, totals * keep, tp25 * keep, run["names"])["weighted_ap"]
    if group == "all" and run["dataset"] == "gc10":
        keep = np.array([name != "rolled_pit" for name in run["names"]]) & (totals > 0)
        metrics["macro9"] = float(ap[keep].mean()) if keep.any() else None
    return metrics, ap


def localization(run, group="slender"):
    """Diagnostic per-GT errors for one-to-one matches at conf >= .25 and IoU >= .30."""
    rows = {}
    for frame in run["frames"]:
        valid = groups(frame)[group]
        matched = match(frame, np.ones(len(valid), dtype=bool), [0.30])[:, 0]
        for i in np.flatnonzero(valid):
            indices = np.flatnonzero((matched == i) & (np.asarray(frame["scores"]) >= 0.25))
            key = (frame["name"], int(i))
            if not len(indices):
                rows[key] = None
                continue
            j = int(indices[0])
            gt = np.asarray(frame["truth"][i])
            pred = np.asarray(frame["boxes"][j])
            size = gt[2:] - gt[:2]
            short = int(np.argmin(frame["targets"][i][3:]))
            long = 1 - short
            bias = (pred - gt).reshape(2, 2)
            center = abs(bias.mean(0)) / size
            length = abs(bias[1] - bias[0]) / size
            covered = np.maximum(0, np.minimum(gt[2:], pred[2:]) - np.maximum(gt[:2], pred[:2])) / size
            rows[key] = {"short_center": float(center[short]), "short_length": float(length[short]),
                         "long_center": float(center[long]), "long_length": float(length[long]),
                         "coverage": float(covered[long]), "iou": frame["ious"][i][j],
                         "index": j, "confidence": frame["scores"][j]}
    return rows


def error_summary(rows):
    values = [row for row in rows.values() if row is not None]
    out = {"gt": len(rows), "matched": len(values), "missed": len(rows) - len(values)}
    for key in ("short_center", "short_length", "long_center", "long_length", "coverage", "iou"):
        v = [row[key] for row in values]
        out[key] = {"mean": float(np.mean(v)), "median": float(np.median(v))} if v else None
    return out


def common_errors(reference, candidate, group="slender"):
    a, b = localization(reference, group), localization(candidate, group)
    assert a.keys() == b.keys()
    common = [k for k in a if a[k] and b[k]]
    return {"reference": error_summary({key: a[key] for key in common}),
            "candidate": error_summary({key: b[key] for key in common}),
            "gained": sum(a[key] is None and b[key] is not None for key in a),
            "lost": sum(a[key] is not None and b[key] is None for key in a)}


def assignment(run, group):
    rows = []
    total = 0
    for i, frame in enumerate(run["frames"]):
        include = groups(frame)[group]
        total += int(include.sum())
        rows.extend([[i, *p] for p in frame["tal"]] if include.all() else
                    [[i, *p] for p in frame["tal"] if include[int(p[0])]])
    values = np.asarray(rows).reshape(-1, 7)
    out = {"gt": total, "positive_count": len(values)}
    for stride in (8, 16, 32):
        part = values[values[:, 2] == stride]
        weight = part[:, 3]
        bound = 14.99
        if run["mode"] == "grid":
            grids = json.loads((ROOT / "configs" / "regression_grids.json").read_text("utf-8"))
            bound = grids[run["dataset"]]["levels"][str(stride)]["cap"] - 0.01
        clipped = part[:, 5] > bound
        out[str(stride)] = {
            "count": len(part), "gt_covered": len({(i, j) for i, j in part[:, :2]}),
            "positive_fraction": len(part) / max(1, len(values)),
            "quality_fraction": float(weight.sum() / max(1e-12, values[:, 3].sum())),
            "raw_overflow": int((part[:, 4] > 14.99).sum()), "encoded_overflow": int(clipped.sum()),
            "negative_offsets": int((part[:, 6] < 0).sum()),
            "overflow_fraction": float(clipped.mean()) if len(part) else None,
            "overflow_quality_fraction": float(weight[clipped].sum() / max(1e-12, weight.sum())),
        }
    return out


def summarize(run):
    reports = {}
    for group in groups(run["frames"][0]):
        reports[group], ap = group_metrics(run, group)
        if group == "all":
            native = np.asarray(run["native_ap"])
            delta = float(np.abs(ap - native).max())
            np.testing.assert_allclose(ap, native, atol=1e-7, rtol=0)
    if run["dataset"] == "gc10":
        support = json.loads((ROOT / "reports" / "support.json").read_text("utf-8"))
        unseen = set(support["gc10"]["val_unseen_sources"])
        frames = [f for f in run["frames"] if f["name"] in unseen]
        assert len(frames) == 20 and len({f["source"] for f in frames}) == 20
        for group in ("all", "slender", "other"):
            reports["unseen_" + group] = group_metrics(run, group, frames)[0]
    return {"name": run["name"], "sha256": run["sha256"], "max_native_ap_error": delta,
            "input_shapes": sorted({tuple(f["shape"]) for f in run["frames"]}),
            "groups": reports,
            "errors": {k: error_summary(localization(run, k)) for k in ("slender", "other", "rescued")},
            "assignment": {k: assignment(run, k) for k in ("slender", "other", "rescued")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    for name in parser.parse_args().runs:
        result = summarize(load_run(name))
        path = ROOT / "runs" / name / "validation" / "metrics.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(name, result["groups"]["all"]["macro_ap"], result["groups"]["slender"]["weighted_ap"])
