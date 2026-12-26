"""Check the D3 paper against saved tables. Standard library only, no inference."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "reports/steel_v3"
EVIDENCE = BASE / "independent"
SNAPSHOT = ROOT / "reports/handoff_20261222"
DOC = EVIDENCE / "细长钢材缺陷检测应用方法论文.docx"
MD = EVIDENCE / "应用方法论文.md"
ORIGINAL = (".gitignore", "README.md", "docs/目标与接续.md", "reports/实验台账.md")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def read(path):
    return json.loads(path.read_bytes())


def rows(stem):
    with (EVIDENCE / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def verify_file(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def near(value, expected):
    if not math.isclose(float(value), float(expected), rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Inconsistent table values: {value} and {expected}")


def development():
    outcomes = {}
    for ds in ("neu", "gc10"):
        folder = BASE / "gain" / ds
        verdict = read(folder / "formal.json")
        assert verdict["development_only"] and verdict["decision"]["accepted"]
        verify_file(folder / "development_lock2.json", verdict["lock"])
        verify_file(folder.parent / "train_lock.json", verdict["train"])
        for role in ("best", "last"):
            fn = folder / (role + ".json")
            verify_file(fn, verdict["files"][fn.relative_to(ROOT).as_posix()])
            comparisons = read(fn)["comparisons"]
            for arm, records in comparisons.items():
                for metric, item in records.items():
                    near(statistics.mean(item["scores"]), item["candidate"])
                    near(statistics.mean(item["reference_scores"]), item["reference"])
                    near(item["candidate"] - item["reference"], item["value"])
                    key = ds, role, arm, metric
                    outcomes[key] = (item["candidate"], item["reference"], item["value"], *item["joint95"])
            if role == "best":
                for arm in ("r0", "student"):
                    result = comparisons[arm]["slender"]
                    assert result["value"] >= verdict["decision"]["r0_sd"] and result["joint95"][0] > 0
                direct = comparisons["direct"]["slender"]
                assert direct["value"] < 0 and direct["joint95"][0] < 0 < direct["joint95"][1]
    for r in rows("dev_intervals"):
        values = outcomes.pop(tuple(r[k] for k in ("dataset", "role", "vs", "metric")))
        for k, val in zip(("full", "reference", "diff", "lo", "hi"), values, strict=True):
            near(r[k], val)
    assert not outcomes
    print("Checked both development decisions, best/last results and all 300 contrasts.")


def external():
    summary = read(EVIDENCE / "summary.json")
    assert summary["checks"]["predictions"] == 9 and summary["checks"]["images"] == 6666
    for file, expected in summary["files"].items():
        # Raw predictions, masks and bootstrap arrays are local artifacts.
        if file.startswith(("scripts/", "reports/")):
            verify_file(ROOT / file, expected)
    runs = rows("external_runs")
    for labels, table in summary["tables"].items():
        for name, arm in (("R0", "r0"), ("S", "student"), ("D3", "gain")):
            values = [r for r in runs if (r["targets"], r["method"]) == (labels, name)]
            assert sorted(r["seed"] for r in values) == ["42", "43", "44", "mean"]
            for key in ("all_ap", "slender_ap", "all_project_ap", "slender_project_ap"):
                avg = statistics.mean(float(r[key]) for r in values if r["seed"] != "mean")
                near(avg, table["means"][arm][key])
        for metric in ("all", "slender"):
            result = table["contrasts"]["D3-R0"][metric]
            k = metric + "_ap"
            near(result["difference"], table["means"]["gain"][k] - table["means"]["r0"][k])
            assert result["joint95"][1] > 0 and (result["joint95"][0] > 0) == (metric == "all")
    for row in rows("external_differences"):
        rec = summary["tables"][row["targets"]]["contrasts"][row["comparison"]][row["metric"]]
        near(row["difference"], rec["difference"])
        for key, values in (("image", "image95"), ("joint", "joint95")):
            near(row[key + "_low"], rec[values][0])
            near(row[key + "_high"], rec[values][1])
        assert row["finding"] == rec["finding"]
    print("Checked nine predictions via their saved summaries and both annotation versions.")


def paper():
    md = MD.read_text("utf-8")
    with zipfile.ZipFile(DOC) as z:
        assert z.testzip() is None
        xml = ET.fromstring(z.read("word/document.xml"))
        assert len(list(xml.iter(M + "oMath"))) == 3
        assert len(list(xml.iter(W + "footnoteReference"))) == 9
        assert len(list(xml.iter(W + "tbl"))) == 9
        for tbl in xml.iter(W + "tbl"):
            for row in tbl.iter(W + "tr"):
                cells = ["".join(node.text or "" for node in cell.iter(W + "t")) for cell in row.iter(W + "tc")]
                assert "| " + " | ".join(cells) + " |" in md, cells
    for word in ("首创", "加速", "跨域泛化", "生产可用"):
        assert word not in md.split("关键词", 1)[0]
    for path in (MD, ROOT / "README.md", ROOT / "docs/目标与接续.md", ROOT / "reports/实验台账.md"):
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text("utf-8")):
            if link.startswith(("http://", "https://", "#")):
                continue
            file = (path.parent / link.split("#")[0]).resolve()
            if file == ROOT / "archive/history.zip":
                continue  # explicit local-only link in the historical ledger
            assert file.is_relative_to(ROOT) and file.exists(), (path, link)
    print("Checked article links, 9 Word/Markdown tables, 3 equations and 9 footnotes.")


def archives():
    """Read the original manifests unchanged. No comparison of new prose to old hashes."""
    check = ROOT / "archive/checks/documentation.json"
    verify_file(check, "810cf432da82de10bd1cb213671d3d818d1f8130fce2fca66b3c7a9af2eb737c")
    catalog = read(check)
    v1 = read(ROOT / "reports/frozen_contour_v1.json")
    for key in ORIGINAL:
        assert v1["files"][key] == catalog[key]
        verify_file(SNAPSHOT / (key + ".snapshot"), catalog[key])
    for key in catalog.keys() - set(ORIGINAL):
        verify_file(ROOT / key, catalog[key])
    bundle = ROOT / v1["bundle"]
    assert v1["sha256"] == "4b26810e51bfe281ed6948cd44a74761e6181f87ef0576fa3066b9f9a8b344ed"
    verify_file(bundle, v1["sha256"])
    with zipfile.ZipFile(bundle) as z:
        assert v1["files"] == json.loads(z.read("sha256.json"))
        assert len(z.namelist()) == len(v1["files"]) + 1
        for key, digest in v1["files"].items():
            assert hashlib.sha256(z.read(key)).hexdigest() == digest, key
            if key not in ORIGINAL:
                verify_file(ROOT / key, digest)
    print(f"Checked {len(catalog)} historical document entries (4 snapshots), {len(v1['files'])} V1 files.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", action="store_true", help="also verify the original, local handoff and V1 files")
    args = parser.parse_args()
    for filename, digest in read(BASE / "paper_manifest.json").items():
        path = (ROOT / filename).resolve()
        assert path.is_relative_to(ROOT)
        verify_file(path, digest)
    development()
    external()
    paper()
    if args.archives:
        archives()
    print("PASS (paper evidence only)")
