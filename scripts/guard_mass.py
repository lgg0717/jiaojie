"""Does the orthogonal condition alter the actual supervision or coordinates on salient boxes?

Training rows use fixed positive examples and the batch-normalized TAL mass. The validation rows
use only stored pre-projection bin expectations from post-NMS predictions, without modifying scores.
"""
import argparse
import gzip
import json

import numpy as np
from scripts.limits_audit import write_table
from scripts.metrics import load_run, groups, localization
from scripts.status import RUNS, REPORT, RUN_RE, read_json
from scripts.trace_stats import EPOCHS, encode


def contribution(name, epoch):
    file = RUNS / name / "assignment" / f"epoch{epoch:03d}.npz"
    with np.load(file, allow_pickle=False) as trace:
        x = trace["rows"]
        nb = int(trace["batches"])
        assert int(trace["epoch"]) == epoch and list(trace["columns"])[7:11] == ["left", "top", "right", "bottom"]
    batch = x[:, 0].astype(int)
    stride = x[:, 2]
    quality = x[:, 4]
    weights = quality / np.maximum(1, np.bincount(batch, weights=quality, minlength=nb)[batch])
    raw = x[:, 7:11]
    span = encode(raw, stride, "span")
    free = encode(raw, stride, "free")
    all_targets = [np.clip(a, 0, 14.99) for a in (raw, span, free)]
    wh = raw[:, :2] + raw[:, 2:]
    slender = wh.max(1) >= 4 * wh.min(1)
    within = stride == 16
    # Include clipping: two different unbounded encodings can yield identical supervised distances.
    span_change = (np.abs(all_targets[0] - all_targets[1]) > 1e-5).any(1)
    free_change = (np.abs(all_targets[0] - all_targets[2]) > 1e-5).any(1)
    guard_change = (np.abs(all_targets[1] - all_targets[2]) > 1e-5).any(1)
    assert np.all(~span_change | (slender & within))
    assert np.all(~guard_change | within)
    records = []
    for key, group in (("slender", slender), ("other", ~slender)):
        row = {"name": name, "epoch": epoch, "group": key, "positive_points": int(group.sum()),
               "group_mass": float(weights[group].sum())}
        for label, cond in (("p4", within), ("span_vs_base", span_change), ("free_vs_base", free_change),
                            ("span_vs_free", guard_change), ("altered_by_both", span_change & free_change)):
            row[label + "_points"] = int((group & cond).sum())
            row[label + "_mass"] = float(weights[group & cond].sum())
        records.append(row)
    return records


def decode(bins, mode):
    wh = bins[:2] + bins[2:]
    pivot = np.maximum(15., 4 * wh[::-1]) if mode == "span" else 15.
    ratio = 1. + 2 * np.maximum(wh - pivot, 0) / np.maximum(1., wh)
    return bins * np.tile(ratio, 2)


def retained(name):
    run = load_run(name)
    loc = localization(run)
    with gzip.open(RUNS / name / "validation" / "origins.json.gz", "rt", encoding="utf-8") as f:
        record = json.load(f)
    assert run["sha256"] == record["sha256"]
    rows = []
    for frame in run["frames"]:
        masks = groups(frame)
        by_frame = record["frames"][frame["name"]]
        for i in np.flatnonzero(masks["slender"]):
            k = int(i)
            target = frame["targets"][k]
            truth = np.array(frame["truth"][k])
            short = min(truth[2:] - truth[:2])
            hit = loc[frame["name"], k]
            level, span_active, free_active, guarded = 0, 0, 0, 0
            discrepancy = 0.
            if hit:
                src = by_frame[hit["index"]]
                level = int(src[1])
                if level == 16:
                    bins = np.array(src[4:8])
                    span = decode(bins, "span")
                    free = decode(bins, "free")
                    discrepancy = float(np.max(np.abs(span - free)) * 16)
                    guarded = int(discrepancy > .001)
                    span_active = int(np.max(np.abs(span - bins)) * 16 > .001)
                    free_active = int(np.max(np.abs(free - bins)) * 16 > .001)
            rows.append({"name": name, "image": frame["name"], "gt": k, "class": run["names"][int(target[0])],
                         "rescued": int(masks["rescued"][k]), "short_input_px": float(short),
                         "matched": int(bool(hit)), "stride": level, "span_changes": span_active,
                         "free_changes": free_active, "guard_changes": guarded,
                         "max_side_difference_px": discrepancy})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="store_true", help="read the nine training snapshots too")
    args = parser.parse_args()
    train, val = [], []
    for folder in sorted(RUNS.iterdir()):
        if not RUN_RE.fullmatch(folder.name) or not (folder / "validation" / "metrics.json").is_file():
            continue
        name = folder.name
        record = read_json(folder / "record.json")
        if record["spec"]["loss"] not in ("base", "free", "span"):
            continue
        if args.training and (folder / "assignment" / "epoch100.npz").is_file():
            for epoch in EPOCHS:
                train.extend(contribution(name, epoch))
        if (folder / "validation" / "origins.json.gz").exists():
            val.extend(retained(name))
    if val:
        write_table("guard_matched.csv", val)
    if train:
        write_table("guard_training.csv", train)
    print(len(train), "training rows", len(val), "validation GTs")


if __name__ == "__main__":
    main()
