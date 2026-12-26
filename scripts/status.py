"""Check experiment histories and export an append-independent ledger from run artifacts."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REPORT = ROOT / "reports"
METRIC = "metrics/mAP50-95(B)"
RUN_RE = re.compile(r"(neu|gc10)_([a-z0-9]+)_s(4[234])")
EXTRA_CELLS = {"fpnspan": ("fpn", "span"), "p3dwspan": ("p3dw", "span"),
               "fullfree": ("r0", "free"), "fullgrid": ("r0", "grid")}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text("utf-8-sig"))


def as_percent(value):
    return value * 100 if value is not None else None


def history(directory):
    path = directory / "results.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if rows and None in rows[-1].values():
        rows.pop()  # a reader can see an incomplete last line during training
    if [int(r["epoch"]) for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Epoch counter is discontinuous in {path}")
    if not all(math.isfinite(float(x)) for r in rows for x in r.values()):
        raise ValueError(f"Non-finite results in {path}")
    return rows


def check_files(directory, record, data, spec):
    for field, file in (("best", "best.pt"), ("last", "last.pt")):
        assert digest(directory / "weights" / file) == record[f"{field}_sha256"], file
    for path, expected in spec["code_and_config"].items():
        original = ROOT / path
        if digest(original) != expected:
            snapshots = (directory / original.name, directory / "source" / path,
                         RUNS / "sources" / expected / original.name)
            if not any(p.is_file() and digest(p) == expected for p in snapshots):
                raise ValueError(f"Missing source snapshot {directory.name} {path} {expected}")
    ref = read_json(ROOT / "evidence" / "baseline.json")
    assert spec["splits"] == {k: v["split_manifest_sha256"] for k, v in ref["splits"].items()
                              if k.startswith(spec["dataset"] + "_")}
    assert spec["pretrained"] == ref["weights"]["weights/yolo11n.pt"]
    data["history_sha256"] = digest(directory / "results.csv")
    data["args_sha256"] = digest(directory / "args.yaml")
    data["record_sha256"] = digest(directory / "record.json")


def read_row(directory, verify=False):
    name = directory.name
    dataset, variant, seed = RUN_RE.fullmatch(name).groups()
    record = read_json(directory / "record.json")
    spec = record["spec"]
    assert dataset == spec["dataset"] and int(seed) == spec["seed"]
    if variant in EXTRA_CELLS:
        assert (spec["architecture"], spec["loss"]) == EXTRA_CELLS[variant]
        assert spec["ablation_lock"] == digest(REPORT / "cell_lock.json")
        assert name in read_json(REPORT / "cell_lock.json")["runs"]
    elif spec["loss"] == "base":
        assert variant == spec["architecture"]
    elif spec["architecture"] == "direct":
        assert variant == "d" + spec["loss"]
    elif spec["architecture"] == "r0":
        assert variant == "fullspan" and spec["loss"] == "span"
    else:
        assert spec["architecture"] == "r2" and variant == spec["loss"]
    rows = history(directory)
    state = record["status"]
    data = dict(name=name, dataset=dataset, variant=variant, seed=int(seed), stage=state,
                started=record["started"], finished=record.get("finished"), epochs=len(rows),
                pid=record["pid"], resumes=len(record.get("resumes", [])),
                torch=record["torch"], ultralytics=record["ultralytics"], gpu=record["gpu"])
    if rows:
        top = max(rows, key=lambda r: (float(r[METRIC]), int(r["epoch"])))
        last = rows[-1]
        window = rows[-11:]
        duration = [float(b["time"]) - float(a["time"]) for a, b in zip(window, window[1:])]
        data.update(csv_last_max_epoch=int(top["epoch"]), csv_max_ap=as_percent(float(top[METRIC])),
                    csv_last_ap=as_percent(float(last[METRIC])), csv_seconds=float(last["time"]),
                    median_epoch_s=statistics.median(duration) if duration else None)
    transfer = directory / "transfer.json"
    if transfer.exists():
        loaded = read_json(transfer)
        data.update(parameters=loaded["parameters"], pretrained_n=loaded["loaded_parameters"],
                    transferred_pct=as_percent(loaded["loaded_parameters"] / loaded["parameters"]),
                    init_sha256=loaded["initial_state_sha256"])
    if state != "completed":
        return data
    assert len(rows) == record["epochs"] == spec["recipe"]["epochs"] == 100
    assert abs(float(top[METRIC]) - record["best_fitness"]) <= 1e-5, name
    data.update(stage="awaiting_eval", best_sha256=record["best_sha256"], last_sha256=record["last_sha256"],
                wall_s=(datetime.fromisoformat(record["finished"]) - datetime.fromisoformat(record["started"])).total_seconds(),
                recipe_sha256=spec["code_and_config"]["configs/steel.yaml"], pretrained_sha256=spec["pretrained"],
                splits=json.dumps(spec["splits"], sort_keys=True), code=json.dumps(spec["code_and_config"], sort_keys=True))
    if verify:
        check_files(directory, record, data, spec)
    folder = directory / "validation"
    path = folder / "metrics.json"
    if not path.is_file():
        return data
    result = read_json(path)
    assert result["name"] == name and result["sha256"] == record["best_sha256"]
    assert result["max_native_ap_error"] < 1e-7
    groups = result["groups"]
    assert groups["all"]["n"] == {"neu": 331, "gc10": 349}[dataset]
    assert groups["slender"]["n"] == {"neu": 64, "gc10": 66}[dataset]
    assert groups["slender"]["n"] + groups["other"]["n"] == groups["all"]["n"]
    data.update(stage="validated", validation_sha256=digest(path), native_max_abs=result["max_native_ap_error"],
                input=str(result["input_shapes"]), map=as_percent(groups["all"]["macro_ap"]),
                map50=as_percent(groups["all"]["macro_ap50"]), map75=as_percent(groups["all"]["macro_ap75"]),
                gc10_map9=as_percent(groups["all"].get("macro9")),
                slender_macro=as_percent(groups["slender"]["macro_ap"]),
                slender_wo_main=as_percent(groups["slender"]["without_dominant"]))
    for group in ("slender", "other", "horizontal", "vertical", "rescued", "remaining"):
        for field in ("weighted_ap", "weighted_ap50", "weighted_ap75", "r50"):
            data[group + "_" + field] = as_percent(groups[group].get(field))
    if dataset == "gc10":
        data["unseen_present_macro"] = as_percent(groups["unseen_all"]["macro_ap"])
        for group in ("slender", "other"):
            data[f"unseen_{group}"] = as_percent(groups[f"unseen_{group}"]["weighted_ap"])
    for key, value in result["errors"]["slender"].items():
        data["slender_" + key] = value["mean"] if isinstance(value, dict) else value
    for stride, level in ((8, "p3"), (16, "p4"), (32, "p5")):
        for key, value in result["assignment"]["slender"][str(stride)].items():
            data["tal_" + level + "_" + key] = value
    if verify:
        data["predictions_sha256"] = digest(folder / "predictions.json.gz")
    return data


def collect(verify=False):
    data = []
    for directory in RUNS.iterdir():
        if not RUN_RE.fullmatch(directory.name) or not (directory / "record.json").is_file():
            continue
        data.append(read_row(directory, verify))
    data.sort(key=lambda row: row["started"])
    reference = {}
    for row in data:
        if row["stage"] != "validated":
            continue
        spec = read_json(RUNS / row["name"] / "record.json")["spec"]
        key = row["dataset"], row["seed"], spec["architecture"]
        recipe = (row["pretrained_sha256"], row["recipe_sha256"], row["splits"], row["input"], row["torch"],
                  row["ultralytics"], row["gpu"])
        assert reference.setdefault(row["dataset"], recipe) == recipe, row["name"]
        if spec["architecture"] in ("r0", "r2", "direct", "fpn", "p3dw"):
            assert reference.setdefault(key, row["init_sha256"]) == row["init_sha256"], row["name"]
    return data


def structures():
    source = read_json(REPORT / "structure.json")
    revision = REPORT / "structure_direct.json"
    if revision.is_file():
        extra = read_json(revision)
        assert extra["pretrained_sha256"] == source["pretrained_sha256"]
        for dataset in ("neu", "gc10"):
            source[dataset].update(extra[dataset])
    return source


def export(data):
    path = REPORT / "逐次实验.csv"
    columns = list(dict.fromkeys(k for r in data for k in r))
    with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(data)
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="check files and refresh the evidence ledger")
    parser.add_argument("--recent", type=int)
    args = parser.parse_args()
    rows = collect(args.export)
    for r in rows[-args.recent:] if args.recent else rows:
        print(f"{r['name']:<21} {r['stage']:<14} {r['epochs']:3}", end=" ")
        if r["stage"] == "validated":
            print(f"all={r['map']:.3f} thin={r['slender_weighted_ap']:.3f} "
                  f"other={r['other_weighted_ap']:.3f} {r['wall_s'] / 60:.1f} min")
        else:
            print(f"pid={r['pid']} median={r.get('median_epoch_s', 0) or 0:.1f}s "
                  f"elapsed={r.get('csv_seconds', 0) / 60:.1f}min")
    if args.export:
        export(rows)


if __name__ == "__main__":
    main()
