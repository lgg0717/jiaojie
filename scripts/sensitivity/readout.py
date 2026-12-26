"""Validate a completed development student's last.pt using the stock capture validator."""
import gzip,json,sys
from pathlib import Path
from scripts.evaluate import SPLITS, CaptureValidator
from scripts.train import ROOT, RUNS, torch, digest, yaml, write_json
from scripts.metrics import load_run

def evaluate(name):
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError(name)
    run = RUNS / name
    assert not (run/"last_validation"/"metrics.json").exists()
    record = json.loads((run / "record.json").read_text("utf-8"))
    spec = record["spec"]
    dataset = spec["dataset"]
    assert dataset=="neu" and record["epochs"]==60 and spec["seed"] in (42,43,44)
    weights = run / "weights" / "last.pt"
    if record["status"] != "completed" or record["last_sha256"] != digest(weights):
        raise ValueError(f"Not a verified final checkpoint in {name}")
    config = ROOT / "configs" / f"{dataset}.yaml"
    if digest(config) != spec["code_and_config"][config.relative_to(ROOT).as_posix()]:
        raise ValueError("Data config changed since training")
    cfg = yaml.safe_load(config.read_text("utf-8-sig"))
    if cfg["val"] != f"images/{SPLITS[dataset]}" or "test" in cfg:
        raise ValueError("Expected development split")
    args = dict(model=str(weights), data=str(config), mode="val", split="val", task="detect", imgsz=640,
                device="0", batch=8, rect=True, workers=0, plots=False, save_json=False, verbose=False,
                conf=0.001, iou=0.70, max_det=300, quantize=32, channels_last=False, augment=False)
    validator = CaptureValidator(dataset, spec["loss"], args=args, save_dir=run / "last_validation")
    validator(model=str(weights))
    frames = validator.frames
    assert len(frames) == len({frame["name"] for frame in frames}) == {"neu": 144, "gc10": 230}[dataset]
    assert sum(len(frame["targets"]) for frame in frames) == {"neu": 331, "gc10": 349}[dataset]
    names = [cfg["names"][i] for i in range(len(cfg["names"]))]
    saved = {
        "name": name, "dataset": dataset, "seed": spec["seed"], "names": names, "mode": spec["loss"],
        "sha256": record["last_sha256"], "arguments": args, "script_sha256": digest(Path(__file__)),
        "iou_thresholds": validator.iouv.tolist(), "frames": frames,
        "native_ap": validator.metrics.box.all_ap.tolist(),
    }
    saved.update(role="last",epoch=record["epochs"],evaluator_sha256=digest(ROOT/"scripts/evaluate.py"))
    original=load_run(name)
    from scripts.mechanism import identity
    assert identity(original)==identity(saved) and original["iou_thresholds"]==saved["iou_thresholds"]
    output = run / "last_validation" / "predictions.json.gz"
    temp = output.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(saved, stream, separators=(",", ":"), allow_nan=False)
    temp.replace(output)
    from scripts.metrics import summarize
    report = summarize(saved)
    write_json(run / "last_validation" / "metrics.json", report)
    print(name, "mAP", report["groups"]["all"]["macro_ap"],
          "slender", report["groups"]["slender"]["weighted_ap"],
          "other", report["groups"]["other"]["weighted_ap"], flush=True)



if __name__=="__main__":
    torch.set_num_threads(2)
    evaluate(*sys.argv[1:])
