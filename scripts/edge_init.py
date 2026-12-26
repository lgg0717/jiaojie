"""Training-image-only calibration for the two pre-existing width configurations."""
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter

from scripts.train import ROOT, RUNS, digest, write_json, timestamp, torch, build_detector
from scripts.status import REPORT, read_json
from scripts.support import source_id
from scripts.guided_train import state_hash
from models.edge_transfer import Layout, Moments, edge_pairs, contrasts
from models.regression import SpanProjection
from ultralytics.nn.tasks import load_checkpoint
import cv2
import numpy as np

MODES = ("edge", "global")
NC = {"neu": 6, "gc10": 10}
FEED = ("model.16.cv2.conv/0", "model.19.cv2.conv/0", "model.22.cv2.conv/0")


def ticket(s):
    return hashlib.sha256(("steel-20261217-" + s).encode("utf-8")).hexdigest()


def batches(ds):
    """Reproducible stratified samples with no calibration/diagnostic source in common."""
    assert ds in NC
    images = ROOT / "data" / ds / "images" / "train"
    labels = ROOT / "data" / ds / "labels" / "train"
    dims = (200, 200) if ds == "neu" else (2048, 1000)
    pools = {(test, slender): [] for test in (True, False) for slender in (True, False)}
    for path in sorted(images.glob("*.jpg"), key=lambda p: ticket(p.name)):
        txt = labels / (path.stem + ".txt")
        rows = txt.read_text("utf-8-sig").splitlines() if txt.is_file() else []
        boxes = np.array([list(map(float, row.split()[1:])) for row in rows if row.strip()]).reshape(-1, 4)
        size = boxes[:, 2:] * dims
        assert np.all(size > 0)
        thin = bool((size.max(1) >= 4 * size.min(1)).any())
        group = source_id(ds, path.name)
        check = int(ticket(group), 16) % 4 == 0
        pools[check, thin].append((path, boxes, group))
    parts = []
    for check, n in ((False, 96), (True, 32)):
        left, right = (pools[check, s][:n] for s in (True, False))
        assert len(left) == len(right) == n, {k: len(v) for k, v in pools.items()}
        parts.append([v for pair in zip(left, right) for v in pair])
    assert not set(v[2] for v in parts[0]) & set(v[2] for v in parts[1])
    return parts


def load(part, ds, device, batch=4):
    for i in range(0, len(part), batch):
        images, labels, ids, windows = [], [], [], []
        for n, (path, boxes, _) in enumerate(part[i:i+batch]):
            assert path.parent.resolve() == ROOT / "data" / ds / "images/train"
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            h0, w0 = img.shape
            assert (h0, w0) == ((200, 200) if ds == "neu" else (1000, 2048))
            w, h = 640, math.ceil(h0 * 640 / w0)
            top = (640 - h) // 2
            gray = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            padded = np.full((640, 640), 114, dtype=np.uint8)
            padded[top:top+h] = gray
            images.append(padded)
            labels.extend((boxes * [w, h, w, h] + [0, top, 0, 0]) / 640)
            ids.extend([n] * len(boxes))
            windows.append([0, top/640, 1, (top + h)/640])
        x = torch.from_numpy(np.stack(images)).to(device).float().unsqueeze(1).expand(-1, 3, -1, -1) / 255
        yield x.contiguous(), (torch.tensor(ids, device=device, dtype=torch.long),
                               torch.tensor(np.array(labels).reshape(-1, 4), device=device, dtype=torch.float32),
                               torch.tensor(windows, device=device, dtype=torch.float32))


def pretrained(ds, s, variant, device):
    assert ds in NC and s in (42, 43, 44) and variant in ("fullspan", "r0")
    folder = RUNS / f"{ds}_{variant}_s{s}"
    meta = read_json(folder / "record.json")
    path = folder / "weights/last.pt"
    assert meta["status"] == "completed" and meta["epochs"] == 100 and meta["last_sha256"] == digest(path)
    old = load_checkpoint(path, device=device, fuse=False)[0].float().eval().requires_grad_(False)
    assert old.yaml["steel_architecture"] == "r0" and old.model[-1].nc == NC[ds]
    assert getattr(old.model[-1].dfl, "mode", "base") == {"fullspan": "span", "r0": "base"}[variant]
    return old, path


@torch.no_grad()
def collect(source, layout, part, ds, device):
    with Moments(layout) as observer:
        for x, tags in load(part, ds, device):
            observer.begin(*tags)
            source(x)
    grams = observer.result()
    return grams, {"images": [v[0].name for v in part], "sources": len(set(v[2] for v in part)),
                   "pairs": {str(k): int(v) for k, v in observer.sizes.items()}}


@torch.no_grad()
def path_errors(source, student, record, part, ds, device):
    """Signed contrast and raw feature error after all preceding projections, at the head inputs."""
    student.to(device).eval()
    g = [record["groups"][k] for k in FEED]
    values = torch.zeros(3, 6, device=device, dtype=torch.float64)
    for x, tags in load(part, ds, device):
        teacher = source(x)[1]["feats"]
        feats = student(x)[1]["feats"]
        for k, (a, b, indices) in enumerate(zip(teacher, feats, g, strict=True)):
            a = a[:, indices]
            assert a.shape == b.shape
            pairs = edge_pairs(*tags, *a.shape[-2:])
            c, d = contrasts(a, pairs), contrasts(b, pairs)
            values[k] += torch.stack([(a-b).square().sum(), a.square().sum(), (c-d).square().sum(), c.square().sum(),
                                      (a*b).sum(), b.square().sum()])
    student.cpu()
    return {f"P{i+3}": dict(global_error=x/y, edge_error=c/d, cosine=z/math.sqrt(y*w))
            for i,(x,y,c,d,z,w) in enumerate(values.tolist())}


def short_report(result):
    return {"median_global": statistics.median(v["global"] for v in result["local_holdout"].values()),
            "median_edge": statistics.median(v["edge"] for v in result["local_holdout"].values()),
            "features": result["features"]}


def compute(ds, seed, variant, device, bank, modes, measure=True):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert set(modes) <= set(MODES)
    source, path = pretrained(ds, seed, variant, device)
    small = build_detector("r1p", NC[ds]).eval()
    layout = Layout(source, small)
    fit, hold = batches(ds)
    print(timestamp(), "calibration", ds, seed, variant, device, flush=True)
    before = state_hash(source)
    gram, sample = collect(source, layout, fit, ds, device)
    print(timestamp(), "diagnostic subset", flush=True)
    check, extra = collect(source, layout, hold, ds, device)
    results = {}
    bank.mkdir(exist_ok=True, parents=True)
    for mode in modes:
        record = layout.project(source, small, gram, mode, check)
        assert record["projected_consumers"] == 72
        weights = bank / (mode + ".pt")
        torch.save(small.state_dict(), weights)
        record.update(init_sha256=state_hash(small), file_sha256=digest(weights))
        if measure:
            record["features"] = path_errors(source, small, record, hold, ds, device)
            record["diagnostic"] = short_report(record)
            print(timestamp(), mode, record["diagnostic"], flush=True)
        results[mode] = record
    assert state_hash(source) == before and not any(m._forward_hooks or m._forward_pre_hooks for m in source.modules())
    meta = {"dataset": ds, "seed": seed, "parent_variant": variant, "parent": path.relative_to(ROOT).as_posix(),
            "parent_sha256": digest(path), "parent_state": before, "device": str(device),
            "fit": sample, "held_out_from_fit": extra, "methods": results,
            "code": {str(p.relative_to(ROOT).as_posix()): digest(p)
                     for p in [ROOT/"models/edge_transfer.py", ROOT/"scripts/edge_init.py"]}}
    write_json(bank / "summary.json", meta)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ds", choices=NC)
    p.add_argument("action", choices=("probe", "split"))
    a = p.parse_args()
    if a.action == "split":
        print([(len(z), len(set(v[2] for v in z))) for z in batches(a.ds)])
    else:
        compute(a.ds, 42, "fullspan", torch.device("cpu"), RUNS/"tmp"/("boundary_"+a.ds), MODES)
