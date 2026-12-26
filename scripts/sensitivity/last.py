"""Run the original last-checkpoint evaluation for just the five NEU baselines."""
import re
import sys
from types import FunctionType
from scripts import status, last_checkpoint
from scripts.train import torch

def limited(fn, **local):
    return FunctionType(fn.__code__, {**fn.__globals__, **local}, fn.__name__, fn.__defaults__, fn.__closure__)

# Use an isolated name parser. Do not change the signed module or its globals.
checked_row=limited(status.read_row, RUN_RE=re.compile(r"(neu)_(r0)_s(4[23456])"))
evaluate=limited(last_checkpoint.evaluate, read_row=checked_row)

def run(mode):
    assert mode in ("write","verify")
    torch.set_num_threads(2)
    seen=[]
    for seed in range(42,47):
        n=f"neu_r0_s{seed}"
        row=checked_row(status.RUNS/n, verify=True)
        assert row["stage"]=="validated" and row["epochs"]==100 and row["resumes"]==0
        print(n, row["csv_last_max_epoch"], row["input"], row["map"],flush=True)
        spec=status.read_json(status.RUNS/n/"record.json")["spec"]
        seen.append({k:spec[k] for k in ("dataset","architecture","loss","recipe","splits","pretrained")})
        assert seen[0]==seen[-1]
        evaluate(n,mode=="verify" or seed<45)
    print("Five NEU last.pt evaluations checked with the same recipe and validation identities.")

if __name__=="__main__":
    run(*sys.argv[1:])
