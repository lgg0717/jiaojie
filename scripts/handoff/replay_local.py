"""Recheck frozen runs after the handoff. Only the verified data path is mapped, in memory."""
import argparse
import gzip
import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import yaml
from scripts.status import ROOT, RUNS, read_json, digest, history
from scripts.metrics import load_run
from scripts.sensitivity import joint, decision

ARMS = {"bandwidth": "bw_neu_tied", "aperture": "apw_neu_keep"}


def relocated(r):
    ds = r["dataset"]
    assert ds in ("neu", "gc10") and __debug__
    rel = f"configs/{ds}.yaml"
    active = ROOT / rel
    source = ROOT / "archive/frozen" / rel
    lock = read_json(ROOT / "reports/bandwidth/study_lock.json")
    provenance = lock["relocation"]
    assert digest(ROOT / provenance["source_copy"]) == provenance["source_lock_sha256"]
    assert digest(source) == provenance["changes"][rel]["before"]
    assert digest(active) == provenance["changes"][rel]["after"]
    cfg, prev = (yaml.safe_load(x.read_text("utf-8-sig")) for x in (active, source))
    orig = Path(prev["path"]).parents[1]
    assert orig == ROOT.parent / "yolov11" and Path(prev["path"]) == orig / "data" / ds
    assert Path(cfg["path"]) == ROOT / "data" / ds and "test" not in cfg
    assert prev | {"path": cfg["path"]} == cfg
    assert cfg["train"] == "images/train" and cfg["val"] == ("images/val" if ds == "neu" else "images/valid")
    assert r["arguments"]["data"] in (str(orig / rel), str(active))
    assert r["arguments"]["split"] == "val" and r["arguments"]["mode"] == "val"
    return dict(r, arguments=dict(r["arguments"], data=str(active)))


def local_anchor(ds):
    r, counts = real_anchor(ds)
    return relocated(r), counts


real_anchor = joint.anchor


def checked_arguments(n):
    meta = read_json(RUNS / n / "record.json")
    ds = meta["spec"]["dataset"]
    ref = load_run(f"{ds}_r0_s{meta['spec']['seed']}")
    assert meta["spec"]["splits"] == read_json(RUNS / ref["name"] / "record.json")["spec"]["splits"]
    for role, folder in joint.FOLDER.items():
        with gzip.open(RUNS / n / folder / "predictions.json.gz", "rt", encoding="utf8") as f:
            r = json.load(f)
        args = relocated(ref)["arguments"]
        assert r["arguments"] == dict(args, model=str(RUNS / n / f"weights/{role}.pt"))
        assert r["names"] == ref["names"] and r["iou_thresholds"] == ref["iou_thresholds"]
        assert all(a[k] == b[k] for a,b in zip(r["frames"],ref["frames"],strict=True)
                   for k in ("name","source","size","shape","targets","truth"))


def audit(method, n, verify):
    checked_arguments(n)
    auditor = importlib.import_module(f"scripts.{method}.audit")
    def from_disk(name):
        r = load_run(name)
        return relocated(r) if name.startswith("neu_r0_s") else r
    with patch.object(auditor, "load_run", from_disk):
        auditor.examine(n, verify)


def compare(method, prefix, mode):
    for s in (42, 43, 44):
        checked_arguments(f"{prefix}_s{s}")
    with patch.object(joint, "anchor", local_anchor):
        decision.run(method, prefix, mode)


def interrupted_replay():
    name = "apw_neu_keep_s44"
    original, replay = RUNS / "interrupted_20261222_2338" / name, RUNS / name
    a, b = history(original), history(replay)
    assert len(a) == 51 and len(b) == 60
    assert read_json(original / "record.json")["spec"] == read_json(replay / "record.json")["spec"]
    assert read_json(original / "transfer.json") == read_json(replay / "transfer.json")
    assert not (original / "validation").exists()
    assert all({k:v for k,v in x.items() if k!="time"} == {k:v for k,v in y.items() if k!="time"}
               for x,y in zip(a,b[:51],strict=True))
    assert all(digest(original / f"coverage/epoch{i:03}.json") == digest(replay / f"coverage/epoch{i:03}.json")
               for i in range(1,52))
    return dict(path=original.relative_to(ROOT).as_posix(), epochs=51, included=False, identical_except_time=True,
                files={p.relative_to(original).as_posix():digest(p) for p in original.rglob("*") if p.is_file()})


def run(method, step):
    assert __debug__ and sys.dont_write_bytecode and ROOT == Path.cwd().resolve()
    prefix = ARMS[method]
    gate = importlib.import_module(f"scripts.{method}.gate")
    lock = gate.verify_lock()
    assert lock["spec"]["seeds"] == [42,43,44]
    if method == "aperture":
        stops = read_json(gate.REPORT / "retrospective_stops.json")
        assert stops["aperture"] == digest(gate.LOCK)
        assert [stops["decisions"][m]["result"] for m in ("rim","flexure")] == ["stop_neu"]*2
    proofs = {}
    for s in (42,43,44):
        n = f"{prefix}_s{s}"
        p = RUNS / n
        if step == "existing" and not (p / f"{method}_audit.json").is_file():
            continue
        if step == "finish":
            assert read_json(p / "record.json")["status"] == "completed"
            from scripts.series import execute
            for label, module in (("validation","scripts.evaluate"),("last_validation","scripts.sensitivity.readout")):
                if not (p / label / "metrics.json").is_file():
                    assert gate.status()["next_run"] == n
                    assert not (p / label / "predictions.json.gz").exists()
                    if execute(n+"_"+label, module, [n]):
                        raise RuntimeError((n, label))
        audit(method, n, step != "finish")
        proofs[n] = digest(p / f"{method}_audit.json")
    if step == "existing":
        return
    if step == "finish":
        compare(method, prefix, "write")
    compare(method, prefix, "verify")
    state = gate.status()
    print(state, flush=True)
    evidence = dict(verified=proofs,adapter=digest(Path(__file__)),study=digest(gate.LOCK),
                    decision=digest(gate.REPORT / prefix.split("_")[-1] / "decision.json"),
                    comparison="frozen and current config digests, exact roots, splits, arguments, ordered frame truth")
    if method == "aperture":
        evidence.update(interruption=interrupted_replay(), retrospective_stops=digest(gate.REPORT/"retrospective_stops.json"))
    out = gate.REPORT / "local_replay.json"
    if out.exists():
        assert read_json(out) == evidence
    else:
        with out.open("x",encoding="utf8") as f:
            json.dump(evidence,f,indent=2,ensure_ascii=False,allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=ARMS)
    parser.add_argument("step", choices=["existing","finish","verify"])
    opt = parser.parse_args()
    run(opt.method, opt.step)
