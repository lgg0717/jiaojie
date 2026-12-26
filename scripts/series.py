"""Run a finite, explicit list of paired experiments serially on the local GPU."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def log(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *args, flush=True)


def execute(name, module, arguments):
    with (RUNS / f"{name}.log").open("a", encoding="utf-8") as stdout, \
            (RUNS / f"{name}.err").open("a", encoding="utf-8") as stderr:
        process = subprocess.Popen([sys.executable, "-u", "-m", module, *arguments],
                                   cwd=ROOT, stdout=stdout, stderr=stderr)
        log("started", process.pid, module, *arguments)
        code = process.wait()
        log("finished", process.pid, module, *arguments, "exit", code)
        return code


def run_series(names):
    failed = []
    for name in names:
        dataset, variant, seed = name.split("_")
        path = RUNS / name
        record = path / "record.json"
        if not path.exists():
            code = execute(name, "scripts.train", [dataset, variant, seed[1:]])
            if code:
                failed.append(name)
                log("training failed", name)
                break
        if not record.is_file() or json.loads(record.read_text("utf-8"))["status"] != "completed":
            log("unverified, refusing to overwrite", name)
            failed.append(name)
            break
        if not (path / "validation" / "metrics.json").is_file():
            code = execute(name + "_eval", "scripts.evaluate", [name])
            if code:
                failed.append(name + "_eval")
                log("evaluation needs review", name)
    log("end of series, failures", failed)
    return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    tests = parser.parse_args().names
    if not all(re.fullmatch(r"(?:neu|gc10)_[a-z0-9]+_s4[234]", name) for name in tests):
        parser.error("Use run names such as neu_r0_s42")
    raise SystemExit(run_series(tests))
