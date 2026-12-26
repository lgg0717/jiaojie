"""Lock the single selected design, its contrasts, evidence available and recipe before seeds 43 and 44.

The local, append-independent file is a reproducibility aid, not an externally registered protocol.
"""
import argparse
from datetime import datetime
import json

from scripts.status import REPORT, ROOT, RUNS, collect, digest, read_json

LOCK = REPORT / "confirmation_lock.json"
VARIANTS = ("r0", "direct", "dspan", "dfree")
DATA = ("neu", "gc10")
SEEDS = (42, 43, 44)
HASHES = ("init_sha256", "best_sha256", "last_sha256", "record_sha256", "history_sha256", "args_sha256",
          "validation_sha256", "predictions_sha256")
FILES = (
    "configs/steel.yaml", "configs/neu.yaml", "configs/gc10.yaml", "weights/yolo11n.pt", "evidence/baseline.json",
    "models/steel.py", "models/direct.py", "models/regression.py", "models/grid.py", "configs/regression_grids.json",
    "scripts/train.py", "scripts/series.py", "scripts/trace_train.py", "scripts/gray_cache.py",
    "scripts/pack_gc10.py", "reports/gc10_cache_checks.json", "runs/cache/gc10_train_640.json",
    "scripts/evaluate.py", "scripts/metrics.py", "scripts/support.py", "scripts/bootstrap.py", "scripts/diagnose.py",
    "scripts/lock_confirmation.py", "reports/开发实验锁定.md", "reports/一次压缩修正_预设.md", "reports/三种子确认锁定.md",
    "reports/单种子筛查_dspan.md", "reports/bootstrap_dspan_r0_direct_dfree_1seed.json",
    "docs/研究方案_v1.md",
)


def core_names(seeds):
    return [f"{d}_{v}_s{s}" for s in seeds for v in VARIANTS for d in DATA]


def files():
    return {k: digest(ROOT / k) for k in FILES}


def evidence(row):
    return {k: row[k] for k in HASHES}


def create():
    if LOCK.exists():
        raise RuntimeError("An existing confirmation lock cannot be overwritten")
    rows = collect(verify=True)
    assert not any((RUNS / name).exists() for name in core_names([43, 44]))
    assert all(row["seed"] == 42 for row in rows)
    complete = {row["name"]: evidence(row) for row in rows if row["stage"] == "validated"}
    assert all(k in complete for k in core_names([42]))
    doc = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "scope": "local development train, val/valid only",
           "candidate": "dspan", "references": ["r0", "direct", "dfree"], "seeds": list(SEEDS),
           "screening_seed": 42, "next": core_names([43, 44]),
           "core": core_names(SEEDS), "files": files(), "completed_at_lock": complete,
           "other_at_lock": {row["name"]: [row["stage"], row["epochs"]] for row in rows if row["name"] not in complete},
           "splits": {d: read_json(RUNS / (d + "_r0_s42") / "record.json")["spec"]["splits"] for d in DATA},
           "primary_reference": "r0", "bootstrap_unit": {"neu": "image", "gc10": "source_id"},
           "paired_draws": 5000, "bootstrap_seed": 20261214, "holm": ["neu_all", "neu_slender", "gc10_all", "gc10_slender"],
           "test_authorized": False}
    with LOCK.open("x", encoding="utf-8") as stream:
        json.dump(doc, stream, ensure_ascii=False, indent=2)
    print("Locked", doc["created_at"], "completed", len(complete), "other", doc["other_at_lock"])


def check(require_all):
    recorded = read_json(LOCK)
    assert recorded["files"] == files()
    index = {r["name"]: r for r in collect(verify=True)}
    for name, hashes in recorded["completed_at_lock"].items():
        assert hashes == evidence(index[name])
    matched = []
    for name in recorded["core"]:
        if name not in index or index[name]["stage"] != "validated":
            if require_all:
                raise ValueError("Missing validated core experiment " + name)
            continue
        row = index[name]
        recipe = read_json(RUNS / name / "record.json")["spec"]
        assert recipe["splits"] == recorded["splits"][row["dataset"]]
        if row["seed"] != 42:
            assert datetime.fromisoformat(row["started"]) > datetime.fromisoformat(recorded["created_at"])
            for key, value in recipe["code_and_config"].items():
                assert recorded["files"][key] == value, (name, key)
        matched.append(name)
    print("Verified", len(matched), "of", len(recorded["core"]), "core runs. Lock SHA256", digest(LOCK))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    if args.create:
        create()
    check(args.complete)
