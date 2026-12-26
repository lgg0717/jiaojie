"""Paired batch-one timing on local training images after the method is frozen."""
from pathlib import Path
from time import perf_counter_ns
import argparse
import sys
import numpy as np
from scripts.contour import study,source
from scripts.status import digest,read_json,ROOT,RUNS
from scripts.crossfit import folds
from scripts.crossfit.capture import pixels
from scripts.train import torch,timestamp
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression
from models.contour.evidence import collect


def summary(a):
    a=np.asarray(a,np.float64)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)))


@torch.inference_mode()
def measure(arm,seed,n=144):
    a=study.verify()
    assert arm in a["arms"] and (study.OUT/arm/"decision.json").is_file()
    assert seed in source.SEEDS
    paths=[RUNS/f"neu_r0_s{seed}/weights/best.pt",RUNS/source.student(seed)/"weights/best.pt"]
    for p in paths: assert digest(p)==read_json(p.parents[1]/"record.json")["best_sha256"]
    detector,student=(load_checkpoint(p,device=torch.device("cuda:0"),fuse=True)[0].float().eval() for p in paths)
    fn,_,artifact=study.build(a["arms"][arm],seed)
    raw=read_json(study.OUT/arm/"decision.json")
    assert artifact==raw["artifact"][str(seed)]
    rng=np.random.default_rng(20261228)
    names=rng.permutation(sorted(folds.verify()))[:n+24].tolist()
    result=[]
    def plain(model,x):
        y=model(x)
        dets=non_max_suppression(y,0.001,0.70,multi_label=True,max_det=300)
        return [v.cpu().numpy() for v in dets]

    def adjusted(x):
        obs,_=collect(x,student(x),(16,16,656,656))
        return fn({k:t.cpu().numpy() for k,t in obs.items()})

    runners={"r0":lambda x:plain(detector,x),"student":lambda x:plain(student,x),"adjusted":adjusted}
    for i,name in enumerate(names):
        x=pixels([name])
        item={"name":name,"ms":{},"predictions":{}}
        for tag in rng.permutation(list(runners)).tolist():
            torch.cuda.synchronize()
            start=perf_counter_ns()
            out=runners[tag](x)
            torch.cuda.synchronize()
            item["ms"][tag]=(perf_counter_ns()-start)/1e6
            item["predictions"][tag]=len(out[0])
        if i>=24: result.append(item)
    assert len(result)==n and len({q["name"] for q in result})==n
    summary_ms={tag:summary([v["ms"][tag] for v in result]) for tag in runners}
    diff=summary([v["ms"]["adjusted"]-v["ms"]["r0"] for v in result])
    report=dict(study=digest(study.LOCK),method=arm,seed=seed,training_only=True,
                data="NEU train",batch=1,hw=[672,672],precision="FP32",fused=True,
                warmup=24,device=torch.cuda.get_device_name(0),torch=torch.__version__,
                threads=torch.get_num_threads(),finish=timestamp(),timing_code=digest(Path(__file__)),
                scope="preprocessed GPU tensor through NMS to CPU arrays, including calibration; no file IO or H2D",
                measurements=result,summary_ms=summary_ms,difference_ms=diff)
    print(summary_ms,diff,flush=True)
    return report


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("seed",type=int,choices=source.SEEDS)
    opt=parser.parse_args()
    torch.set_num_threads(2)
    study.cv2.setNumThreads(1)
    dest=study.OUT/opt.arm/f"timing_s{opt.seed}.json"
    assert not dest.exists()
    folds.put(dest,measure(opt.arm,opt.seed))
