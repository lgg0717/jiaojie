"""Execute a single eligible three-seed block. Never enqueue a dependent dataset or control arm."""
import argparse
from scripts.transverse.gate import DATA,CONFIGS,RUNS,SEEDS,bank,status,read_json
from scripts.series import execute, log


def require(tag,module,run):
    result=execute(tag,module,[run])
    if result:
        raise RuntimeError(f"{module} failed on {run} with code {result}")


def run_block(ds,v):
    for seed in SEEDS:
        n=f"tv_{ds}_{v}_s{seed}"
        st=status()
        if n in [r["name"] for r in st["completed"]]:
            log(n,"already verified")
            continue
        assert st["next_run"]==n,st["result"]
        folder=RUNS/n
        if not (bank(n)/"summary.json").exists():
            require(n+"_prepare","scripts.transverse.prepare",n)
        assert (bank(n)/"summary.json").exists()
        if not folder.is_dir():
            require(n,"scripts.transverse.trial",n)
        assert read_json(folder/"record.json")["status"]=="completed",n
        if not (folder/"validation/metrics.json").exists():
            require(n+"_eval","scripts.evaluate",n)
        require(n+"_audit","scripts.transverse.audit",n)
        row=status()["completed"][-1]
        assert n==row["name"]
        log("verified",n,row["scores"],"vs R0",row["delta"])
    st=status()
    log(ds,v,st["means"][ds+"_"+v],st["result"],st["next_run"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset",choices=DATA)
    ap.add_argument("variant",choices=CONFIGS)
    opt=ap.parse_args()
    run_block(opt.dataset,opt.variant)
