"""Cross-check historical arguments, prediction provenance, timing and linked deliverables."""
from .audit import validate
from .base import B, C, OUT, DATASETS, ROOT, WORK, LOCK, yaml
from .evaluate import ARMS, R, seeds, weight, read, path
import re
import numpy as np


def confirm():
    validate()
    cfg = yaml.safe_load((ROOT/"configs/steel.yaml").read_text("utf8"))
    for name in ("audit","overview","fusion_check"):
        C.check(C.load(OUT/(name+".json"))["files"])
    for d in DATASETS:
        for s in seeds(d,"R0"):
            args = weight(d,"best","R0",s).parents[1]/"args.yaml"
            actual = yaml.safe_load(args.read_text("utf8"))
            assert all(str(v)==str(actual[k]) for k,v in cfg.items()) and actual["seed"]==s
        for role in R.ROLES:
            for a in ARMS:
                for s in seeds(d,a):
                    rec = read(d,role,a,s)
                    assert rec["student_sha256"]==C.sha(weight(d,role,a,s))
                    receipt = C.load(path(d,role,a,s).with_suffix(".check"))
                    assert receipt["protocol"]==C.sha(LOCK)
                    assert len(rec["frames"])==receipt["frames"]
                    C.check(C.load(WORK/"statistics"/d/role/f"{a}_{s}.json")["files"])
    print("PASS | 8 R0 configurations and 88 readouts",flush=True)
    fusion = B.read_csv(OUT/"fusion_check.csv")
    assert len(fusion)==24
    for device,k in (("cpu","equal_archive"),("cuda:0","equal_common")):
        part = [r for r in fusion if r["fuse"]==device]
        assert sum(int(r[k]) for r in part)==sum(int(r["n"]) for r in part)==2244
    for d in DATASETS:
        elapsed = []
        for s in C.SEEDS:
            data = C.load(WORK/"timing"/d/f"s{s}.json")
            C.check(data["files"])
            rows = data["measurements"]
            assert [v["index"] for v in rows]==list(range(24,168))
            assert all(sorted(row["order"])==sorted(ARMS[:-1]) for row in rows)
            elapsed.append({a:np.percentile([r[a] for r in rows],[50,95]) for a in ARMS[:-1]})
        for r in B.read_csv(OUT/"timing.csv"):
            if r["ds"]==d:
                expected=np.median([t[r["arm"]] for t in elapsed],axis=0)
                np.testing.assert_allclose(expected,[float(r["p50_ms"]),float(r["p95_ms"])],rtol=0,atol=1.e-10)
    for p in OUT.glob("*.md"):
        for url in re.findall(r"\]\(([^)]+)\)",p.read_text("utf8")):
            if not url.startswith(("https://","http://","#")):
                assert (p.parent/url).exists(),(p,url)
    print("PASS | timing percentiles, fusion replay and local links",flush=True)


if __name__=="__main__":
    assert __debug__
    confirm()
