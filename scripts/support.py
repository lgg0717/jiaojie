"""Measure DFL support and sampling independently of predictions, on local development labels."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"neu": "val", "gc10": "valid"}


def source_id(dataset, name):
    if dataset == "neu":
        return Path(name).stem
    prefix, group, coil, frame = Path(name).stem.split("_")
    assert prefix == "img" and group.isdigit() and coil.isalnum() and frame.isdigit()
    return coil


def load_labels(dataset, split):
    if split not in ("train", SPLITS[dataset]):
        raise ValueError("Only development data are allowed")
    folder = ROOT / "data" / dataset
    folder_labels = folder / "labels" / split
    images = {}
    for path in sorted((folder / "images" / split).glob("*.jpg")):
        with Image.open(path) as image:
            width, height = image.size
            pixel_hash = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        label = folder_labels / (path.stem + ".txt")
        lines = label.read_text("utf-8").splitlines() if label.exists() else []
        rows = np.array([list(map(float, row.split())) for row in lines if row.strip()]).reshape(-1, 5)
        rows *= [1, width, height, width, height]
        assert (rows[:, 3:] > 0).all()
        images[path.name] = {"size": (width, height), "source": source_id(dataset, path.name),
                             "hash": pixel_hash, "targets": rows}
    return images


def geometry(images, names):
    all_rows = []
    for filename, entry in images.items():
        scale = 640 / max(entry["size"])
        for idx, (cls, x, y, width, height) in enumerate(entry["targets"]):
            short, long = sorted((width, height))
            all_rows.append((filename, idx, entry["source"], names[int(cls)], width >= height,
                             short, short * scale, long * scale, long / short))
    rows = np.array(all_rows, dtype=[("image", "U128"), ("index", "i4"), ("source", "U128"),
                                   ("class", "U64"), ("horizontal", "?"), ("native_short", "f8"),
                                   ("short", "f8"), ("long", "f8"), ("ar", "f8")])
    out = {"images": len(images), "boxes": len(rows), "sources": len(set(x["source"] for x in images.values())),
           "classes": {}, "examples": []}
    for category in ["all", *names]:
        subset = rows if category == "all" else rows[rows["class"] == category]
        thin = subset[subset["ar"] >= 4]
        stats = {"boxes": len(subset), "slender": len(thin), "horizontal": int(thin["horizontal"].sum()),
                 "vertical": int((~thin["horizontal"]).sum()), "slender_sources": len(set(thin["source"]))}
        out["classes"][category] = stats
        if not len(thin):
            continue
        if category != "all":
            median = np.median(thin["ar"])
            example = thin[np.argmin(abs(thin["ar"] - median))]
            out["examples"].append({"category": category, "image": str(example["image"]),
                                    "target": int(example["index"]), "ar": float(example["ar"])})
        for key in ("ar", "native_short", "short", "long"):
            stats[key + "_q25_med_q75"] = np.quantile(thin[key], [0.25, 0.5, 0.75]).tolist()
        small = thin["short"]
        large = thin["long"]
        unsupported = []
        for stride in [8, 16, 32]:
            too_long, few_cells = large > 29.98 * stride, small < 2 * stride
            unsupported.append(too_long | few_cells)
            stats[f"s{stride}"] = {"long_exceeds": int(too_long.sum()), "short_lt_two": int(few_cells.sum()),
                                    "either": int((too_long | few_cells).sum())}
        stats["joint_conflict"] = int(np.logical_and.reduce(unsupported).sum())
        length = large / 16
        threshold = np.maximum(15, 4 * small / 16)
        # Best-case centered anchor, before distance clipping. Separate from actual TAL assignments.
        compressed = length - (2 / 3) * np.maximum(length - threshold, 0)
        stats["p4_rescued_center"] = int(((length > 29.98) & (compressed <= 29.98)).sum())
        stats["p4_still_over_center"] = int((compressed > 29.98).sum())
    return out


def main():
    audit = {}
    for dataset, valid in SPLITS.items():
        config = yaml.safe_load((ROOT / "configs" / f"{dataset}.yaml").read_text("utf-8-sig"))
        names = [config["names"][i] for i in range(len(config["names"]))]
        train = load_labels(dataset, "train")
        val = load_labels(dataset, valid)
        training_sources = {entry["source"] for entry in train.values()}
        training_pixels = set(entry["hash"] for entry in train.values())
        unseen = [name for name, entry in val.items() if entry["source"] not in training_sources]
        duplicates = [name for name, entry in val.items() if entry["hash"] in training_pixels]
        row = {"train": geometry(train, names), "val": geometry(val, names),
               "same_source_count": len(training_sources & {x["source"] for x in val.values()}),
               "val_same_pixels_as_train": duplicates, "val_unseen_sources": unseen}
        if dataset == "gc10":
            row["unseen"] = geometry({key: val[key] for key in unseen}, names)
        audit[dataset] = row
        for name in ("train", "val", "unseen"):
            if name in row:
                print(dataset, name, row[name]["images"], row[name]["classes"]["all"], flush=True)
        print("Matching sources", row["same_source_count"], "pixel duplicates", len(duplicates), flush=True)
    output = ROOT / "reports" / "support.json"
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
