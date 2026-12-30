"""Verify the versioned NEU/GC10 inputs and the direct initialization weight."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "handoff" / "direct_baseline" / "DATA_MANIFEST.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--strict-extra", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected = {row["path"] for row in manifest["files"]}
    missing, bad = [], []
    for row in manifest["files"]:
        path = ROOT / row["path"]
        if not path.is_file():
            missing.append(row["path"])
            continue
        size = path.stat().st_size
        sha = digest(path)
        if size != row["bytes"] or sha != row["sha256"]:
            bad.append({"path": row["path"], "bytes": size, "sha256": sha})

    extras = []
    if args.strict_extra:
        for base in (ROOT / "data", ROOT / "weights"):
            if not base.exists():
                continue
            for path in base.rglob("*"):
                if path.is_file() and path.suffix.lower() in {".jpg", ".txt", ".pt"}:
                    rel = path.relative_to(ROOT).as_posix()
                    if rel not in expected:
                        extras.append(rel)

    print(json.dumps({"expected": len(expected), "missing": missing, "bad": bad, "extra": extras}, ensure_ascii=False))
    return 1 if missing or bad or extras else 0


if __name__ == "__main__":
    sys.exit(main())
