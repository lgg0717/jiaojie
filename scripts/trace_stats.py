"""Summarize observed post-augmentation positives. These counts are not validation detections."""

import argparse
import csv
import json

import numpy as np

from scripts.status import ROOT, RUNS, RUN_RE, REPORT, digest

EPOCHS = (1, 5, 20, 50, 80, 90, 91, 95, 100)


def encode(raw, step, mode):
    """Independent NumPy recomputation for raw target distances in feature cells."""
    if mode == "linear":
        return np.where(step[:, None] == 16, raw * 0.5, raw)
    if mode == "side":
        return np.where(step[:, None] == 16, raw - (2 / 3) * np.maximum(raw - 7.5, 0), raw)
    if mode not in {"span", "free"}:
        return raw.copy()
    wh = raw[:, :2] + raw[:, 2:]
    pivot = 15 if mode == "free" else np.maximum(15.0, 4.0 * wh[:, ::-1])
    factor = 1 - (2 / 3) * np.maximum(wh - pivot, 0) / np.maximum(1.0, wh)
    return np.where(step[:, None] == 16, raw * np.tile(factor, (1, 2)), raw)


def ratio(a, b):
    return float(a / b) if b else None


def summarize_array(rows, mode, batches, dataset=None):
    ids = rows[:, 0].astype(int)
    stride, quality = rows[:, 2], rows[:, 4]
    raw, pred = rows[:, 7:11], rows[:, 11:15]
    assert np.isfinite(rows).all() and np.isin(stride, (8, 16, 32)).all()
    weights = quality / np.maximum(1.0, np.bincount(ids, weights=quality, minlength=batches)[ids])
    extent = raw[:, :2] + raw[:, 2:]
    assert (extent > 0).all()
    short_axis = extent.argmin(1)
    index = np.arange(len(raw))
    short = extent[index, short_axis]
    long = extent[index, 1 - short_axis]
    thin = long >= 4 * short
    corrected = encode(raw, stride, mode)
    hypothetical = encode(raw, stride, "span")
    error = pred - raw
    center_error = np.abs(error[:, 2:] - error[:, :2]) / (2 * extent)
    size_error = np.abs(error[:, 2:] + error[:, :2]) / extent
    if mode == "grid":
        grids = json.loads((ROOT / "configs" / "regression_grids.json").read_text("utf-8"))
        levels = grids[dataset]["levels"]
        bound = np.select([stride == s for s in (8, 16, 32)], [levels[str(s)]["cap"] - 0.01 for s in (8, 16, 32)])
        clipped = corrected.max(1) > bound
    else:
        clipped = corrected.max(1) > 14.99
    overflow = raw.max(1) > 14.99
    probe_overflow = hypothetical.max(1) > 14.99
    changes = np.any(np.abs(hypothetical - raw) > 1e-5, axis=1)
    groups = {"all": np.ones(len(raw), bool), "thin": thin, "other": ~thin}
    result = []
    for group, select in groups.items():
        for s in (0, 8, 16, 32):
            take = select if s == 0 else (select & (stride == s))
            total = weights[take].sum()
            row = {
                "group": group, "stride": s, "n": int(take.sum()),
                "fraction": ratio(take.sum(), select.sum()),
                "quality_fraction": ratio(total, weights[select].sum()),
                "batch_normalized_mass": total, "global_fraction": ratio(total, weights.sum()),
            }
            for key, mask in (("raw_over", overflow), ("encoded_over", clipped),
                              ("negative_offset", raw.min(1) < 0), ("span_over", probe_overflow),
                              ("span_changes", changes), ("span_recovers", overflow & ~probe_overflow),
                              ("short_lt_two", short < 2), ("short_lt_one", short < 1)):
                chosen = take & mask
                row[key] = int(chosen.sum())
                row[key + "_mass_frac"] = ratio(weights[chosen].sum(), total)
            for key, values in (("short_center", center_error[index, short_axis]),
                                ("short_length", size_error[index, short_axis]),
                                ("long_center", center_error[index, 1 - short_axis]),
                                ("long_length", size_error[index, 1 - short_axis])):
                row[key] = ratio((weights[take] * values[take]).sum(), total)
            result.append(row)
    return result


def analyze(name, partial=False):
    path = RUNS / name
    record = json.loads((path / "record.json").read_text(encoding="utf-8"))
    mode = record["spec"]["loss"]
    rows = []
    for epoch in EPOCHS:
        source = path / "assignment" / f"epoch{epoch:03d}.npz"
        if not source.exists() and partial:
            continue
        with np.load(source, allow_pickle=False) as file:
            values, count = file["rows"], int(file["batches"])
            assert int(file["epoch"]) == epoch
            assert count == {"neu": 81, "gc10": 115}[record["spec"]["dataset"]]
            assert values.shape[1] == 15 and list(file["columns"])[7] == "left"
            assert values[:, 0].min() >= 0 and values[:, 0].max() < count
            info = {"name": name, "epoch": epoch, "batches": count, "sha256": digest(source)}
            rows.extend({**info, **r} for r in summarize_array(values, mode, count, record["spec"]["dataset"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    names = args.names or sorted(p.name for p in RUNS.iterdir() if RUN_RE.fullmatch(p.name)
                                 and (p / "assignment" / "epoch100.npz").exists())
    rows = []
    for name in names:
        assert RUN_RE.fullmatch(name)
        values = analyze(name, args.partial)
        rows.extend(values)
        thin = [e for e in values if e["group"] == "thin" and not e["stride"]]
        if thin:
            denom = sum(e["batch_normalized_mass"] for e in thin)
            masses = [sum(e[key + "_mass_frac"] * e["batch_normalized_mass"] for e in thin) / denom * 100
                      for key in ("raw_over", "encoded_over", "span_changes", "span_recovers")]
            print(name, len(thin), "epochs  raw, post, would change, would recover / %",
                  " ".join(f"{v:.3f}" for v in masses))
    if rows:
        target = REPORT / ("trace_subset.csv" if args.names or args.partial else "trace_all.csv")
        with target.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
