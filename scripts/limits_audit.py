"""Post hoc checks for the P4 range hypothesis and the competing full-width annotation prior.

Only reads saved validation predictions and NMS provenance. Never changes training or official detections.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

from scripts.status import REPORT, RUNS, read_json, RUN_RE, digest
from scripts.metrics import group_metrics, groups, load_run

import numpy as np


def write_table(name, rows):
    with (REPORT / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def canvas(size, shape):
    """Effective image extent in the padded 640 validation input, using sizes only."""
    sz = np.array(size[::-1])
    active = np.ceil(sz * (640 / max(sz)))
    lower = np.floor((np.array(shape[::-1]) - active) / 2)
    return lower, lower + active


def ious(truth, pred):
    left, right = np.maximum(truth[:, None, :2], pred[:, :2]), np.minimum(truth[:, None, 2:], pred[:, 2:])
    intersection = (right - left).clip(min=0).prod(-1)
    union = (truth[:, 2:] - truth[:, :2]).prod(-1)[:, None] + (pred[:, 2:] - pred[:, :2]).prod(-1) - intersection
    return intersection / (union + 1e-7)


def maximum(bounds, anchors, radius=240):
    """Best IoU for each grid point, for a box containing the point with all four sides <= radius."""
    left = np.clip(bounds[:2], anchors - radius, anchors)
    right = np.clip(bounds[2:], anchors, anchors + radius)
    return ious(bounds[None], np.column_stack((left, right)))[0]


def feasible(bounds, anchors):
    dist = np.column_stack((anchors - bounds[:2], bounds[2:] - anchors)) / 16
    admissible = np.min(dist, axis=1) >= 0
    length = (bounds[2:] - bounds[:2]) / 16

    def count(pivot):
        ratio = 1 - (2 / 3) * np.maximum(length - pivot, 0) / length
        encoded = dist * np.tile(ratio, 2)
        return int((admissible & (np.max(encoded, axis=1) <= 14.99)).sum())

    return {"original": count(np.inf), "span": count(np.maximum(15, 4 * length[::-1])),
            "free": count(15), "inside": int(admissible.sum())}


def bound_rows(run):
    rows = []
    for frame in run["frames"]:
        lower, upper = canvas(frame["size"], frame["shape"])
        width, height = frame["shape"][::-1]
        x = np.arange(8, width, 16)
        y = np.arange(8, height, 16)
        anchors = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        masks = groups(frame)
        for i, item in enumerate(frame["truth"]):
            bounds = np.asarray(item)
            wh = bounds[2:] - bounds[:2]
            axis = int(wh.argmax())
            coverage = wh[axis] / (upper - lower)[axis]
            source = frame["targets"][i]
            ar = max(source[3:]) / min(source[3:])
            cap = maximum(bounds, anchors).max()
            continuous = (np.minimum(480, wh) / wh).prod()
            assert cap <= continuous + 1e-7
            cells = feasible(bounds, anchors)
            if cells["original"]:
                assert abs(cap - 1) < 1e-5
            assert cells["free"] >= cells["span"] >= cells["original"]
            rows.append({"dataset": run["dataset"], "image": frame["name"], "gt": i,
                         "category": run["names"][int(source[0])], "source": frame["source"],
                         "slender": int(masks["slender"][i]), "rescued": int(masks["rescued"][i]),
                         "horizontal": int(not axis), "ar": ar, "long": wh.max(), "short": wh.min(),
                         "fraction_of_frame": float(coverage), "best_p4_iou": float(cap),
                         "continuous_upper": float(continuous), **cells})
    return rows


def bound_summary(rows):
    out = {"n": len(rows), "sources": len(set(r["source"] for r in rows))}
    for key in ("inside", "original", "span", "free"):
        out["any_point_" + key] = sum(r[key] > 0 for r in rows)
    for level in (50, 75, 80, 85, 90, 95):
        out[f"impossible_at_{level}"] = sum(r["best_p4_iou"] < level / 100 for r in rows)
    out["upper_quartiles"] = np.percentile([r["best_p4_iou"] for r in rows], [25, 50, 75]).tolist()
    out["frame_quartiles"] = np.percentile([r["fraction_of_frame"] for r in rows], [25, 50, 75]).tolist()
    out["over_95pct"] = sum(r["fraction_of_frame"] >= .95 for r in rows)
    out["categories"] = {cls: sum(r["category"] == cls for r in rows)
                         for cls in sorted(set(r["category"] for r in rows))}
    return out


def extend(boxes, origin, size, shape):
    """Competing hypothesis. This function has no access to GTs, scores, class IDs or dataset."""
    lower, upper = canvas(size, shape)
    changed = np.zeros(len(boxes), dtype=bool)
    result = boxes.copy()
    assert len(boxes) == len(origin)
    for j, (box, src) in enumerate(zip(boxes, origin)):
        if src[1] != 16:
            continue
        width = box[2:] - box[:2]
        axis = int(width.argmax())
        if width[1 - axis] <= 0 or width[axis] < 4 * width[1 - axis]:
            continue
        if min(src[4 + axis], src[6 + axis]) < 14:
            continue
        changed[j] = True
        result[j, axis] = lower[axis]
        result[j, axis + 2] = upper[axis]
    return result, changed


def prior_predictions(name):
    assert RUN_RE.fullmatch(name) and name.split("_")[1] in ("r0", "r2", "direct")
    run = load_run(name)
    assert run["mode"] == "base"
    path = RUNS / name / "validation"
    with gzip.open(path / "origins.json.gz", "rt", encoding="utf-8") as f:
        provenance = json.load(f)
    assert provenance["sha256"] == run["sha256"] == digest(path.parent / "weights" / "best.pt")
    assert provenance["columns"][4:8] == [f"mean_bin_{i}" for i in "ltrb"]
    changed = hits = 0
    revised = []
    for frame in run["frames"]:
        src = provenance["frames"][frame["name"]]
        boxes = np.array(frame["boxes"], dtype=np.float32).reshape(-1, 4)
        updated, mask = extend(boxes, src, frame["size"], frame["shape"])
        changed += int(mask.sum())
        hits += int((mask & (np.array(frame["scores"]) >= .25)).sum())
        original = np.asarray(frame["ious"], dtype=np.float32).reshape(len(frame["truth"]), len(boxes))
        gt = np.array(frame["truth"], dtype=np.float32).reshape(-1, 4)
        np.testing.assert_allclose(ious(gt, boxes), original, rtol=0, atol=2e-6)
        modified = original.copy()
        modified[:, mask] = ious(gt, updated[mask])
        revised.append(dict(frame, boxes=updated.tolist(), ious=modified.tolist()))
    return {**run, "frames": revised}, changed, hits


def prior(name):
    run, changed, hits = prior_predictions(name)
    reference = read_json(RUNS / name / "validation" / "metrics.json")["groups"]
    row = {"name": name, "changed": changed, "changed_ge_025": hits}
    for group in ("all", "slender", "rescued", "remaining", "other"):
        actual = reference[group]
        adjusted, _ = group_metrics(run, group)
        for metric in (("macro_ap",) if group == "all" else ("weighted_ap", "weighted_ap75", "r50")):
            key = group + "_" + metric
            row[key] = actual[metric] * 100
            row[key + "_extended"] = adjusted[metric] * 100
            row[key + "_pp"] = (adjusted[metric] - actual[metric]) * 100
    return row


def check():
    """Compare analytic optimum to all integer endpoint choices on a small grid, including outside anchors."""
    offsets = np.indices((5, 5, 5, 5)).reshape(4, -1).T * [-1, -1, 1, 1]
    centers = np.arange(-2, 8)
    anchors = np.stack(np.meshgrid(centers, centers), -1).reshape(-1, 2)
    for target in (np.array([1, 0, 6, 3]), np.array([-1, 2, 1, 9]), np.array([0, 0, 5, 5])):
        scores = maximum(target, anchors, radius=4)
        for anchor, upper in zip(anchors, scores):
            all_choices = offsets + np.tile(anchor, 2)
            np.testing.assert_allclose(upper, ious(target[None], all_choices).max(), atol=1e-12, rtol=0)
    rows = np.array([[80., 120., 560., 146.]] * 4)
    sources = [[0, 16, 0, 0, 14, 2, 15, 2], [1, 32, 0, 0, 14, 2, 15, 2],
               [2, 16, 0, 0, 13.99, 2, 15, 2], [3, 16, 0, 0, 14, 2, 13.99, 2]]
    x, flags = extend(rows, sources, [200, 200], [672, 672])
    assert flags.tolist() == [True, False, False, False]
    assert x[0].tolist() == [16., 120., 656., 146.] and np.array_equal(x[1:], rows[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", action="store_true", help="also evaluate available, verified baseline provenance")
    args = parser.parse_args()
    check()
    summary = {}
    all_rows = []
    for data in ("neu", "gc10"):
        rows = bound_rows(load_run(data + "_r0_s42"))
        assert len(rows) == {"neu": 331, "gc10": 349}[data]
        all_rows.extend(rows)
        summary[data] = {
            "all": bound_summary(rows),
            "slender": bound_summary([r for r in rows if r["slender"]]),
            "rescued": bound_summary([r for r in rows if r["rescued"]]),
            "remaining": bound_summary([r for r in rows if r["slender"] and not r["rescued"]]),
        }
        print(data, summary[data]["rescued"])
    write_table("grid_ceiling.csv", all_rows)
    summary["self_check"] = {"tested_anchors": 300, "tried_boxes_per_anchor": 625, "sha256": digest(Path(__file__))}
    (REPORT / "grid_ceiling.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    if args.prior:
        results = []
        for path in sorted(RUNS.glob("*_s4?/validation/origins.json.gz")):
            name = path.parents[1].name
            if RUN_RE.fullmatch(name) and name.split("_")[1] in ("r0", "r2", "direct"):
                row = prior(name)
                results.append(row)
                print(name, row["changed_ge_025"], "slender wAP pp", round(row["slender_weighted_ap_pp"], 2))
        assert results
        write_table("edge_prior.csv", results)


if __name__ == "__main__":
    main()
