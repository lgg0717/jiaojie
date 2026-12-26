"""Synchronous image/coil resampling. Recompute each AP curve from matched detections."""

import argparse
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

from scripts.metrics import ROOT, RECALL_GRID, integrate, load_run, pool

N_BOOT = 5000
SEED = 20261214
PRIMARY = ("all", "slender")


def bootstrap_counts(run):
    """Draw whole images for NEU and all frames of a sampled coil together for GC10."""
    sources = [f["source"] for f in run["frames"]]
    groups, index = np.unique(sources, return_inverse=True)
    assert len(groups) == {"neu": 144, "gc10": 127}[run["dataset"]]
    rng = np.random.default_rng(SEED)
    size = len(groups)
    draws = rng.integers(0, size, size=(N_BOOT, size))
    frequency = np.zeros((N_BOOT + 1, size), dtype=np.int32)
    frequency[0] = 1  # row zero must reproduce the original point estimate exactly
    np.add.at(frequency, (np.arange(1, N_BOOT + 1)[:, None], draws), 1)
    assert np.all(frequency.sum(1) == size)
    return frequency[:, index].astype(np.float64)


def resample_ap(correct, image_id, totals, counts):
    """Exact 101-point trapezoidal AP, skipping flat recall stretches between TPs.

    At each recall grid point below the maximum, the interpolated precision is the
    envelope at the first TP with strictly higher recall. The duplicate final
    recall sentinel in Ultralytics 8.4.192 sets the value at maximum recall to 0.
    Duplicates within a resampled unit repeat adjacent to their original detection.
    """
    hits = np.flatnonzero(correct)
    if not hits.size:
        return np.zeros(len(counts))
    image_id = np.asarray(image_id)
    # For every original TP, count predictions up to that TP by source image.
    segments = np.searchsorted(hits, np.arange(hits[-1] + 1))
    predecessors = np.zeros((len(hits), counts.shape[1]))
    np.add.at(predecessors, (segments, image_id[:hits[-1] + 1]), 1)
    predecessors = np.cumsum(predecessors, axis=0)
    predicted = counts @ predecessors.T
    copies = counts[:, image_id[hits]]
    tp = np.cumsum(copies, axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(predicted), where=copies > 0)
    envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    recall = tp / np.maximum(totals[:, None], 1)
    stop = np.searchsorted(RECALL_GRID, recall, side="left")
    grid_mass = np.maximum(stop - 0.5, 0) / 100
    return np.sum(envelope * np.diff(grid_mass, axis=1, prepend=0.0), axis=1)


def paired_curves(run, group, counts):
    by_frame, image_ids, classes, _, status = pool(run, group)
    totals = counts @ by_frame
    class_ap = np.zeros_like(totals)
    for i in range(len(run["names"])):
        include = classes == i
        ids = image_ids[include]
        for column in status[include].T:
            active = column != -2
            class_ap[:, i] += resample_ap(column[active] >= 0, ids[active], totals[:, i], counts)
    class_ap /= status.shape[1]
    if group == "all":
        if not np.allclose(class_ap[0], np.mean(run["native_ap"], axis=1), atol=1e-10, rtol=0):
            raise ValueError("AP replay mismatch")
        weights = (totals > 0).astype(float)
    else:
        weights = totals
    curves = {group: np.sum(class_ap * weights, axis=1) / weights.sum(1)}
    if group == "all" and run["dataset"] == "gc10":
        without_pit = weights.copy()
        without_pit[:, run["names"].index("rolled_pit")] = 0
        curves["macro9"] = np.sum(class_ap * without_pit, axis=1) / without_pit.sum(1)
    absent = {name: int(np.sum(totals[1:, i] == 0)) for i, name in enumerate(run["names"]) if totals[0, i]}
    return curves, absent


def describe_difference(curves):
    """Paired per-seed changes and uncertainty due to validation-set resampling."""
    array = np.asarray(curves) * 100
    mean = array.mean(0)
    samples = mean[1:]
    assert np.isfinite(samples).all() and len(samples) == N_BOOT
    smaller = np.count_nonzero(samples <= 0)
    larger = np.count_nonzero(samples >= 0)
    return {"delta_pp": float(mean[0]), "seed_deltas_pp": array[:, 0].tolist(),
            "ci95_pp": np.percentile(samples, [2.5, 97.5]).tolist(),
            "paired_seed_sd_pp": float(array[:, 0].std(ddof=1)) if len(array) > 1 else None,
            "tail_p_two_sided": float(min(1, 2 * (1 + min(smaller, larger)) / (N_BOOT + 1))),
            "n_valid": len(samples)}


def correct_family(tests):
    """Holm step-down adjustment over both datasets and both registered endpoints."""
    bound = 0
    for rank, entry in enumerate(sorted(tests, key=lambda x: x["tail_p_two_sided"])):
        bound = max(bound, (len(tests) - rank) * entry["tail_p_two_sided"])
        entry["holm"] = min(bound, 1.0)


def analyze(dataset, variants, seeds):
    baseline = load_run(f"{dataset}_{variants[0]}_s{seeds[0]}")
    counts = bootstrap_counts(baseline)
    frame_identity = [(f["name"], f["source"], f["targets"]) for f in baseline["frames"]]
    output = {"missing_class_replicates": {}, "paired": {}}
    curves = {}
    for variant in variants:
        collected = {}
        for seed in seeds:
            name = f"{dataset}_{variant}_s{seed}"
            run = load_run(name)
            assert [(f["name"], f["source"], f["targets"]) for f in run["frames"]] == frame_identity
            assert run["seed"] == seed and run["names"] == baseline["names"]
            report = json.loads((ROOT / "runs" / name / "validation" / "metrics.json").read_text("utf-8"))
            assert report["sha256"] == run["sha256"]
            for group in ("all", "slender", "other"):
                paths, missing = paired_curves(run, group, counts)
                output["missing_class_replicates"][group] = missing
                for key, series in paths.items():
                    field = {"all": "macro_ap", "macro9": "macro9"}.get(key, "weighted_ap")
                    target = report["groups"][group][field]
                    if abs(series[0] - target) > 1e-10:
                        raise ValueError(f"Replay mismatch {name} {key} {series[0]} {target}")
                    collected.setdefault(key, []).append(series)
            print("Replayed", name, flush=True)
        curves[variant] = {key: np.array(value) for key, value in collected.items()}
    candidate = variants[0]
    for reference in variants[1:]:
        output["paired"][reference] = {
            metric: describe_difference(value - curves[reference][metric])
            for metric, value in curves[candidate].items()
        }
    return output


def self_check():
    """Compare with literal expansion of images, including repeated hits, gaps and ties."""
    rng = np.random.default_rng(17)
    checked = 0
    for length in [0, 1, 2, 13, 80, 425]:
        for prevalence in [0, 0.1, 0.6, 1]:
            ids = rng.integers(0, 11, length)
            correct = rng.random(length) < prevalence
            counts = rng.integers(0, 5, size=(64, 11))
            totals = counts @ np.bincount(ids[correct], minlength=11) + rng.integers(0, 25, 64)
            actual = resample_ap(correct, ids, totals, counts.astype(float))
            expected = [integrate(np.repeat(correct, row[ids]), count) for row, count in zip(counts, totals)]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            checked += len(expected)
    print("Literal resampling checks", checked, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", help="candidate, followed by reference models")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        self_check()
    if not args.variants:
        return
    if len(args.variants) < 2 or len(set(args.variants)) != len(args.variants):
        parser.error("Provide distinct candidate and reference models")
    if any(not name.isalnum() for name in args.variants) or args.seeds not in ([42], [42, 43, 44]):
        parser.error("Expected model identifiers and paired protocol seeds")
    result = {"candidate": args.variants[0], "references": args.variants[1:],
              "seeds": args.seeds, "replicates": N_BOOT, "random_seed": SEED}
    for dataset in ("neu", "gc10"):
        result[dataset] = analyze(dataset, args.variants, args.seeds)
    for ref in args.variants[1:]:
        correct_family([result[d]["paired"][ref][g] for d in ("neu", "gc10") for g in PRIMARY])
    stem = "_".join(args.variants)
    path = ROOT / "reports" / f"bootstrap_{stem}_{len(args.seeds)}seed.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(path.name)


if __name__ == "__main__":
    main()
