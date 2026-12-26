"""Audit graph wiring and the persisted P4 projection of every signed best and last checkpoint."""
import argparse
import gc
from pathlib import Path
from scripts.train import ROOT, RUNS, write_json, timestamp
from scripts.status import collect, REPORT, read_json, digest
from models.regression import ENCODED, SpanProjection
from models.grid import GridProjection, load_nodes
from scripts.guard_mass import decode

import torch
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.nn.modules.block import DFL
import yaml


def probe(head, mode):
    # 21 positions follow the 16:4:1 ratio. Locations 16–19 include a compact and an off-center long box.
    t = torch.tensor([[10., 1., 10., 1.], [8., 5., 11., 6.], [14., 2., 8., 1.], [2., 14., 3., 9.]])
    expected = torch.full((21, 4), 8.)
    expected[16:20] = t
    bins = torch.nn.functional.one_hot(expected.long(), 16).float() * 100
    logits = bins.reshape(21, 64).T.unsqueeze(0).contiguous()
    actual = head.dfl(logits)[0].T
    if mode == "grid":
        for idx in range(21):
            level = 0 if idx < 16 else (1 if idx < 20 else 2)
            expected[idx] = load_nodes(head.nc).half().float()[level, expected[idx].long()]
    elif mode in ("span", "free"):
        for i in range(16, 20):
            expected[i] = torch.tensor(decode(t[i - 16].double().numpy(), mode))
    elif mode == "linear":
        expected[16:20] *= 2
    elif mode == "side":
        expected[16:20] += 2 * (t - 7.5).relu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    return float((actual - expected).abs().max())


@torch.inference_mode()
def inspect(row, role):
    name = row["name"]
    folder = RUNS / name
    record = read_json(folder / "record.json")
    config = record["spec"]
    arch, mode = config["architecture"], config["loss"]
    weight = folder / "weights" / f"{role}.pt"
    code = digest(weight)
    assert code == record[f"{role}_sha256"]
    model, _ = load_checkpoint(weight, device=torch.device("cpu"), fuse=False)
    head = model.model[-1]
    assert model.yaml["steel_architecture"] == arch
    assert head.i == 23 and list(model.model._modules)[-1] == "23"
    names = yaml.safe_load((ROOT / "configs" / (config["dataset"] + ".yaml")).read_text("utf-8-sig"))["names"]
    assert model.names == (dict(enumerate(names)) if isinstance(names, list) else names)
    assert head.stride.tolist() == [8., 16., 32.] and head.reg_max == 16
    assert sum(p.numel() for p in model.parameters()) == row["parameters"]
    fpn = arch in ("direct", "fpn")
    dw = arch in ("direct", "p3dw")
    assert head.f == ([16, 13, 10] if fpn else [16, 19, 22])
    assert len(model.model) == (18 if fpn else 24)
    assert all(branch[-1].out_channels == 64 for branch in head.cv2)
    assert all(branch[-1].out_channels == head.nc for branch in head.cv3)
    if dw:
        for i in (0, 1):
            a, b = head.cv2[0][i]
            assert a.conv.groups == a.conv.in_channels == a.conv.out_channels == 64 and a.conv.kernel_size == (3, 3)
            assert b.conv.groups == 1 and b.conv.kernel_size == (1, 1)
    else:
        for i in (0, 1):
            assert head.cv2[0][i].conv.groups == 1
    grid_difference = None
    if mode in ENCODED:
        assert isinstance(head.dfl, SpanProjection) and head.dfl.mode == mode
    elif mode == "grid":
        assert isinstance(head.dfl, GridProjection)
        nodes = load_nodes(head.nc)
        grid_difference = (head.dfl.nodes - nodes).abs().amax(1).tolist()
        torch.testing.assert_close(head.dfl.nodes, nodes.half().float(), rtol=0, atol=0)
    else:
        assert type(head.dfl) is DFL
    assert torch.equal(head.dfl.conv.weight.view(-1), torch.arange(16).float())
    assert all(torch.isfinite(p).all() for p in model.state_dict().values() if p.is_floating_point())
    return {"sha256": code, "parameters": row["parameters"], "features": head.f, "depthwise_p3": dw,
            "classes": head.nc, "decoder": type(head.dfl).__name__, "training_mode": mode,
            "max_abs_probe_error": probe(head, mode), "grid_abs_half_error": grid_difference}


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="require all pending training and evaluations to have completed")
    args = parser.parse_args()
    rows = collect(verify=True)
    dest = REPORT / "checkpoint_audit.json"
    sha = digest(Path(__file__))
    previous = read_json(dest) if dest.exists() else {}
    prior = previous.get("runs", {}) if previous.get("script_sha256") == sha else {}
    out = {}
    for row in rows:
        if row["stage"] != "validated":
            assert not args.all, row["name"]
            continue
        name = row["name"]
        if name in prior and all(row[role + "_sha256"] == prior[name][role]["sha256"] for role in ("best", "last")):
            out[name] = prior[name]
        else:
            out[name] = {role: inspect(row, role) for role in ("best", "last")}
            print(name, out[name]["best"]["decoder"], flush=True)
        gc.collect()
    result = {"checked": timestamp(), "runs": out, "script_sha256": sha, "checkpoints": 2 * len(out),
              "max_abs_probe_error": max(item["max_abs_probe_error"] for run in out.values() for item in run.values())}
    write_json(dest, result)
    print("Verified", result["checkpoints"], "checkpoints. Maximum probe error", result["max_abs_probe_error"])


if __name__ == "__main__":
    main()
