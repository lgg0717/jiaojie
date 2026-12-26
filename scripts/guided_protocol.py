"""Bounded, post-confirmation, training-only recovery attempt. Does not select a new architecture."""
import argparse
import json
import statistics
from datetime import datetime

from scripts.status import ROOT, REPORT, RUNS, digest, read_json, history


LOCK = REPORT / "repair_lock.json"
ORIGINAL = ("confirmation", "cell", "source", "matched", "weight_readout")
FILES = (
    "models/guidance.py", "models/direct.py", "models/steel.py", "models/regression.py",
    "scripts/guided_protocol.py", "scripts/guided_train.py", "scripts/guided_check.py",
    "scripts/guided_series.py", "scripts/series.py", "scripts/bootstrap.py", "scripts/ap_components.py",
    "scripts/train.py", "scripts/trace_train.py", "scripts/status.py", "scripts/evaluate.py",
    "scripts/metrics.py", "scripts/support.py", "scripts/gray_cache.py", "scripts/pack_gc10.py",
    "scripts/audit_checkpoints.py", "configs/steel.yaml", "configs/neu.yaml", "configs/gc10.yaml",
    "reports/gc10_cache_checks.json", "runs/cache/gc10_train_640.json", "evidence/baseline.json",
    "reports/修复训练_预设.md", "docs/研究目标_20261217.md", *(f"reports/{k}_lock.json" for k in ORIGINAL)
)
PLAN = [f"kd_{ds}_dspan_s{s}" for ds in ("neu", "gc10") for s in (42, 43, 44)]


def canonical(name):
    assert name in PLAN
    _, ds, _, s = name.split("_")
    return ds, int(s[1:])


def signals(metrics):
    g = metrics["groups"]
    values = dict(all=g["all"]["macro_ap"], slender=g["slender"]["weighted_ap"],
                  other=g["other"]["weighted_ap"])
    if "macro9" in g["all"]:
        values["macro9"] = g["all"]["macro9"]
    return values


def passed(delta):
    """Only the two performance endpoints count. Use this on paired seed means."""
    return delta["slender"] > 0 and delta["all"] >= 0


def completed_means(done):
    assert [row["name"] for row in done] == PLAN[:len(done)]
    result = {}
    for ds in ("neu", "gc10"):
        paired = [row["deltas_pp"]["r0"] for row in done if canonical(row["name"])[0] == ds]
        if len(paired) == 3:
            result[ds] = {k: statistics.mean(row[k] for row in paired) for k in paired[0]}
    return result


def signatures():
    return {p: digest(ROOT / p) for p in FILES}


def reference(name):
    ds, seed = canonical(name)
    data = {}
    for var in ("r0", "dspan", "fullspan"):
        path = RUNS / f"{ds}_{var}_s{seed}"
        rec = read_json(path / "record.json")
        transfer = read_json(path / "transfer.json")
        assert rec["status"] == "completed" and len(history(path)) == rec["epochs"] == 100
        assert rec["spec"]["dataset"] == ds and rec["spec"]["seed"] == seed
        assert rec["spec"]["architecture"] == ("direct" if var == "dspan" else "r0")
        assert rec["spec"]["loss"] == ("base" if var == "r0" else "span")
        m = path / "validation/metrics.json"
        metrics = read_json(m)
        assert metrics["sha256"] == rec["best_sha256"] and metrics["name"] == path.name
        data[var] = dict(run=path.name, record=digest(path / "record.json"), metrics=digest(m),
                         scores=signals(metrics), parameters=transfer["parameters"],
                         initial=transfer["initial_state_sha256"])
        if var == "fullspan":
            teacher = path / "weights/last.pt"
            assert digest(teacher) == rec["last_sha256"]
            data[var].update(teacher=teacher.relative_to(ROOT).as_posix(), last=rec["last_sha256"])
    assert data["r0"]["parameters"] == data["fullspan"]["parameters"]
    assert data["dspan"]["parameters"] <= 0.75 * data["r0"]["parameters"]
    return data


def verify_lock():
    lock = read_json(LOCK)
    assert lock["files"] == signatures() and lock["order"] == PLAN and not lock["test_authorized"]
    assert lock["references"] == {name: reference(name) for name in PLAN}
    return lock


def create():
    assert not LOCK.exists() and not any((RUNS / name).exists() for name in PLAN)
    for key in ORIGINAL:
        old = read_json(REPORT / f"{key}_lock.json")
        assert all(digest(ROOT / file) == h for file, h in old["files"].items()), key
    results = {}
    for device in ("cpu", "cuda"):
        check = REPORT / f"repair_smoke_{device}.json"
        doc = read_json(check)
        assert doc["files"] == signatures() and doc["ok"] and doc["device"] == device
        results[device] = digest(check)
    record = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                  scope="post hoc training intervention, fixed D + Span inference graph, no substitution",
                  order=PLAN, first_dataset=PLAN[:3], second_if_neu_means_pass=PLAN[3:],
                  stop="after all three NEU seeds if mean overall AP falls or mean elongated AP does not increase vs R0",
                  comparisons={"slender": ">", "all": ">="}, descriptive=["other", "gc10.macro9", "per_class"],
                  test_authorized=False, files=signatures(), smoke=results,
                  references={name: reference(name) for name in PLAN})
    with LOCK.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("Locked", record["time"], digest(LOCK))
    assert record == verify_lock()


def read_result(name, lock):
    directory = RUNS / name
    ds, seed = canonical(name)
    r = read_json(directory / "record.json")
    spec = r["spec"]
    assert r["status"] == "completed" and r["epochs"] == len(history(directory)) == 100
    assert spec["repair_lock"] == digest(LOCK) and spec["code_and_config"] == lock["files"]
    assert (spec["dataset"], spec["seed"], spec["architecture"], spec["loss"]) == (ds, seed, "direct", "span")
    assert r["best_sha256"] == digest(directory / "weights/best.pt")
    assert r["last_sha256"] == digest(directory / "weights/last.pt")
    assert spec["teacher_last_sha256"] == lock["references"][name]["fullspan"]["last"]
    assert read_json(directory / "transfer.json")["initial_state_sha256"] == lock["references"][name]["dspan"]["initial"]
    metrics = read_json(directory / "validation/metrics.json")
    assert metrics["name"] == name and metrics["sha256"] == r["best_sha256"]
    assert metrics["max_native_ap_error"] < 1e-7
    scores = signals(metrics)
    changes = {}
    for model, ref in lock["references"][name].items():
        assert scores.keys() == ref["scores"].keys()
        changes[model] = {k: 100 * (scores[k] - ref["scores"][k]) for k in scores}
    return {"name": name, "scores": scores, "deltas_pp": changes}


def decision():
    lock = verify_lock()
    done, pending, outcome = [], None, None
    for i, name in enumerate(PLAN):
        folder = RUNS / name
        if outcome:
            assert not folder.exists(), f"Forbidden extra job {name}"
            continue
        if not (folder / "validation/metrics.json").is_file():
            outcome = "pending"
            pending = name
            continue
        result = read_result(name, lock)
        done.append(result)
        if i == 2 and not passed(completed_means(done)["neu"]):
            outcome = "stopped_after_neu_three_seeds"
    means = completed_means(done)
    if len(done) == len(PLAN):
        outcome = "core_means_pass" if all(passed(d) for d in means.values()) else "means_fail"
    return dict(outcome=outcome, next_run=pending, completed=done, mean_deltas_pp=means, lock=digest(LOCK))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("thresholds", "lock", "status"))
    action = parser.parse_args().action
    if action == "thresholds":
        for run in PLAN:
            print(run, {k: {m: round(v * 100, 7) for m, v in r["scores"].items()} for k, r in reference(run).items()})
    elif action == "lock":
        create()
    else:
        print(json.dumps(decision(), indent=2, allow_nan=False))
