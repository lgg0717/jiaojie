"""Development sensitivity only: evaluate the final trained epoch of every locked core network."""
import argparse
import gzip
import json
from pathlib import Path

from scripts.status import ROOT, RUNS, read_json, read_row, digest
from scripts.train import write_json, torch
from scripts.metrics import summarize, load_run
from scripts.evaluate import CaptureValidator
from scripts.lock_confirmation import LOCK
from scripts.mechanism import identity


def evaluate(name, verify_only=False):
    folder = RUNS / name
    row = read_row(folder, verify=True)
    assert row["stage"] == "validated" and row["epochs"] == 100
    best = load_run(name)
    ckpt = folder / "weights/last.pt"
    out = folder / "last_validation"
    packed = out / "predictions.json.gz"
    meta = out / "metrics.json"
    expected = {"name": name, "dataset": best["dataset"], "names": best["names"], "mode": best["mode"],
                "seed": best["seed"], "sha256": row["last_sha256"], "epoch": 100, "role": "last",
                "arguments": dict(best["arguments"], model=str(ckpt)), "script_sha256": digest(Path(__file__)),
                "evaluator_sha256": digest(ROOT / "scripts/evaluate.py"),
                "best_predictions_sha256": row["predictions_sha256"]}
    assert expected["evaluator_sha256"] == best["script_sha256"]
    assert row["last_sha256"] == digest(ckpt)
    assert expected["arguments"]["split"] == "val" and expected["arguments"]["quantize"] == 32
    if packed.exists():
        with gzip.open(packed, "rt", encoding="utf-8") as f:
            saved = json.load(f)
        assert {k: saved[k] for k in expected} == expected
    else:
        if verify_only:
            raise FileNotFoundError(name)
        validator = CaptureValidator(best["dataset"], best["mode"], args=expected["arguments"].copy(), save_dir=out)
        validator(model=str(ckpt))
        saved = dict(expected, iou_thresholds=validator.iouv.tolist(), frames=validator.frames,
                     native_ap=validator.metrics.box.all_ap.tolist())
        assert identity(best) == identity(saved)
        temporary = packed.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as f:
            json.dump(saved, f, separators=(",", ":"), allow_nan=False)
        temporary.replace(packed)
    assert identity(best) == identity(saved) and best["iou_thresholds"] == saved["iou_thresholds"]
    metrics = summarize(saved)
    if meta.exists() or verify_only:
        assert read_json(meta) == json.loads(json.dumps(metrics, allow_nan=False))
    else:
        write_json(meta, metrics)
    print("Checked final epoch", name, metrics["groups"]["all"]["macro_ap"],
          metrics["groups"]["slender"]["weighted_ap"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="require saved predictions and replay only")
    opts = ap.parse_args()
    torch.set_num_threads(2)
    locked = read_json(LOCK)
    assert not locked["test_authorized"] and all(digest(ROOT / k) == val for k, val in locked["files"].items())
    for name in locked["core"]:
        evaluate(name, opts.verify)
    print("Verified", len(locked["core"]), "final-epoch development evaluations")


if __name__ == "__main__":
    main()
