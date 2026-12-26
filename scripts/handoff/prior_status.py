"""Read the two pre-transfer stop decisions from their full evidence trees, without writing there."""
import json
import os
import subprocess
import sys
from scripts.status import ROOT, digest, read_json


def historical_stops():
    assert __debug__ and sys.dont_write_bytecode
    old = ROOT.parent / "yolov11"
    assert old.resolve() != ROOT and old.resolve().parent == ROOT.parent
    now = read_json(ROOT / "reports/aperture/study_lock.json")
    tracked = {}
    for name in ("rim", "flexure", "visibility", "transverse"):
        rel = f"scripts/{name}/gate.py"
        assert digest(old / rel) == digest(ROOT / rel)
        tracked[rel] = digest(ROOT / rel)
    for name in ("rim", "flexure"):
        rel = f"reports/{name}/study_lock.json"
        assert digest(old / rel) == digest(ROOT / rel) == now["files"][rel]
        tracked[rel] = digest(ROOT / rel)
        for n in read_json(ROOT / rel)["order"][:3]:
            for item in ("record.json", "validation/metrics.json", "validation/predictions.json.gz"):
                rel = f"runs/{n}/{item}"
                assert digest(old / rel) == digest(ROOT / rel) == now["files"][rel], rel
    # Reuse the original path-bound status checks (including all artifacts and dependency hashes).
    query = """
import json,sys
from pathlib import Path
from scripts.rim.gate import status as rim
from scripts.flexure.gate import status as flexure
from scripts.status import ROOT
assert __debug__ and sys.dont_write_bytecode and ROOT == Path.cwd().resolve()
checks = {name: fn() for name,fn in [('rim',rim),('flexure',flexure)]}
assert all(value['result']=='stop_neu' and len(value['completed'])==3 for value in checks.values())
print(json.dumps(checks,ensure_ascii=True,allow_nan=False))
"""
    env = {**os.environ, "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
           "YOLO_CONFIG_DIR": str(ROOT / "runs/.ultralytics"), "PYTHONUTF8": "1"}
    out = subprocess.check_output([sys.executable, "-B", "-c", query], cwd=old, env=env)
    return dict(tracked=tracked, decisions=json.loads(out), aperture=digest(ROOT / "reports/aperture/study_lock.json"),
                timing="after first two keep runs, before replay of interrupted s44")


if __name__ == "__main__":
    result = historical_stops()
    path = ROOT / "reports/aperture/retrospective_stops.json"
    if path.exists():
        assert read_json(path) == result
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    for name, row in result["decisions"].items():
        print(name, row["result"], row["means"])
