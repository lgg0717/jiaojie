"""Secondary paired estimates for geometry, class composition, and post hoc interventions.

The pre-specified main analysis and family are defined in scripts.bootstrap. This supplement
quantifies diagnostic comparisons, without using their endpoints as acceptance rules.
"""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from scripts.bootstrap import N_BOOT, SEED, bootstrap_counts, resample_ap
from scripts.metrics import DOMINANT, group_metrics, load_run, pool
from scripts.status import ROOT, REPORT, RUNS, read_json, digest
from scripts.limits_audit import prior_predictions, write_table

import numpy as np

VARIANTS = ("r0", "direct", "dspan", "dfree", "prior", "cap15", "switch")
TARGET = "dspan"
LABELS = ("map", "map_without_dominant", "slender", "slender_ap75", "slender_r50", "without_dominant",
          "rescued", "rescued_ap75", "remaining", "other")


def load(data, variant, seed):
    name = f"{data}_{variant}_s{seed}"
    if variant == "prior":
        original = f"{data}_direct_s{seed}"
        adjusted, _, _ = prior_predictions(original)
        with (REPORT / "edge_prior.csv").open(encoding="utf-8-sig") as f:
            audit = next(row for row in csv.DictReader(f) if row["name"] == original)
        assert abs(group_metrics(adjusted, "slender")[0]["weighted_ap"] * 100 -
                   float(audit["slender_weighted_ap_extended"])) < 1e-8
        return adjusted
    if variant in ("cap15", "switch"):
        original = f"{data}_dspan_s{seed}"
        with gzip.open(RUNS / original / "validation" / (variant + ".json.gz"), "rt", encoding="utf-8") as f:
            adjusted = json.load(f)
        assert adjusted["name"] == original and adjusted["intervention"] == variant
        assert adjusted["intervention_sha256"] == digest(ROOT / "scripts" / "ceiling.py")
        assert adjusted["sha256"] == read_json(RUNS / original / "record.json")["best_sha256"]
        return adjusted
    return load_run(name)


def combine(array, counts):
    num = (array * counts).sum(1)
    den = counts.sum(1)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def results(run, counts):
    scores = {}
    remove = run["names"].index(DOMINANT[run["dataset"]])
    for group in ("all", "slender", "rescued", "remaining", "other"):
        truth, ids, cls, conf, status = pool(run, group)
        denom = counts @ truth
        values = np.zeros((len(counts), len(run["names"]), status.shape[1]))
        for i in range(len(run["names"])):
            if denom[0, i] == 0:
                continue
            use = cls == i
            which = ids[use]
            for j, col in enumerate(status[use].T):
                active = col != -2
                values[:, i, j] = resample_ap(col[active] >= 0, which[active], denom[:, i], counts)
        means = values.mean(2)
        actual, exact = group_metrics(run, group)
        np.testing.assert_allclose(values[0], exact, rtol=0, atol=1e-10)
        weights = (denom > 0).astype(float) if group == "all" else denom
        k = "map" if group == "all" else group
        scores[k] = combine(means, weights)
        np.testing.assert_allclose(scores[k][0], actual["macro_ap" if k == "map" else "weighted_ap"], atol=1e-9, rtol=0)
        if group in ("all", "slender"):
            wo = weights.copy()
            wo[:, remove] = 0
            scores["map_without_dominant" if group == "all" else "without_dominant"] = combine(means, wo)
        if group in ("slender", "rescued"):
            scores[group + "_ap75"] = combine(values[:, :, 5], weights)
            assert abs(scores[group + "_ap75"][0] - actual["weighted_ap75"]) < 1e-9
        if group == "slender":
            true = (status[:, 0] >= 0) & (conf >= .25)
            hit_counts = np.bincount(ids[true], minlength=len(run["frames"]))
            scores["slender_r50"] = (counts @ hit_counts) / denom.sum(1)
            assert abs(scores["slender_r50"][0] - actual["r50"]) < 1e-9
            assert abs(scores["without_dominant"][0] - actual["without_dominant"]) < 1e-9
    assert set(scores) == set(LABELS)
    return scores


def identity(run):
    return [(item["name"], item["targets"], item["source"], item["shape"], item["truth"]) for item in run["frames"]]


def summarize(candidate, reference, key):
    x, y = (np.asarray([row[key] for row in values]) * 100 for values in (candidate, reference))
    delta = x - y
    samples = delta.mean(0)[1:]
    samples = samples[np.isfinite(samples)]
    assert len(samples) > .99 * N_BOOT
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"candidate": x[:, 0].mean(), "reference": y[:, 0].mean(), "delta": delta[:, 0].mean(),
            "lo": low, "hi": high, "valid": len(samples), "seed_deltas": delta[:, 0].tolist()}


def calculate(data, variants, seeds):
    original = load(data, TARGET, seeds[0])
    ids = identity(original)
    counts = bootstrap_counts(original)
    curves = {}
    for variant in variants:
        curves[variant] = []
        for seed in seeds:
            run = load(data, variant, seed)
            assert identity(run) == ids and run["names"] == original["names"]
            curves[variant].append(results(run, counts))
        print("Recomputed", data, variant, seeds, flush=True)
    matched = {}
    for variant in variants:
        if variant == TARGET:
            continue
        matched[variant] = {key: summarize(curves[TARGET], curves[variant], key) for key in LABELS}
    base = REPORT / f"bootstrap_dspan_r0_direct_dfree_{len(seeds)}seed.json"
    if base.is_file():
        comparison = read_json(base)[data]["paired"]
        for variant in ("r0", "direct", "dfree"):
            for item in ("map", "slender", "other"):
                known = comparison[variant]["all" if item == "map" else item]
                entry = matched[variant][item]
                np.testing.assert_allclose([entry["delta"], entry["lo"], entry["hi"]],
                                           [known["delta_pp"], *known["ci95_pp"]], rtol=0, atol=1e-7)
    return matched


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--screen", action="store_true", help="only seed 42")
    args = ap.parse_args()
    seeds = [42] if args.screen else [42, 43, 44]
    out = {"candidate": TARGET, "seeds": seeds, "bootstrap_seed": SEED, "draws": N_BOOT,
           "scope": "supplementary estimates on local validation only", "script_sha256": digest(Path(__file__))}
    rows = []
    for data in ("neu", "gc10"):
        measures = calculate(data, VARIANTS, seeds)
        out[data] = measures
        for variant in measures:
            for label, fields in measures[variant].items():
                rows.append({"data": data, "candidate_id": TARGET, "reference_id": variant, "endpoint": label, **fields})
    stem = f"mechanism_{len(seeds)}seed"
    (REPORT / f"{stem}.json").write_text(json.dumps(out, indent=2, allow_nan=False), "utf-8")
    write_table(stem + ".csv", rows)
    print(stem)


if __name__ == "__main__":
    main()
