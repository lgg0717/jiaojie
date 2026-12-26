"""One predeclared NEU arm only. Verify best and last before the next seed."""
import argparse
from scripts.bandwidth.gate import MODES,SEEDS,RUNS,status,read_json
from scripts.series import execute,log

def checked(tag,module,n):
    rc=execute(tag,module,[n])
    if rc:raise RuntimeError((n,module,rc))

def run(v):
    for seed in SEEDS:
        n=f"bw_neu_{v}_s{seed}"
        prior=status()
        if n in prior["completed"]:
            log(n,"already verified");continue
        assert prior["next_run"]==n,prior
        d=RUNS/n
        if not d.exists():checked(n,"scripts.bandwidth.trial",n)
        assert read_json(d/"record.json")["status"]=="completed"
        if not (d/"validation/metrics.json").exists():checked(n+"_eval","scripts.evaluate",n)
        if not (d/"last_validation/metrics.json").exists():checked(n+"_last","scripts.sensitivity.readout",n)
        checked(n+"_audit","scripts.bandwidth.audit",n)
        assert status()["completed"][-1]==n
        for f in ("validation","last_validation"):
            r=read_json(d/f/"metrics.json")["groups"]
            log(n,f,"slender",r["slender"]["weighted_ap"],"all",r["all"]["macro_ap"])
    log(status())

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("variant",choices=MODES)
    run(ap.parse_args().variant)
