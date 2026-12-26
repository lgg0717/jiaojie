"""Same-machine end-to-end timing for registered U1 candidate limits."""
from scripts.steel_v2 import common as C
from scripts.steel_v3 import device_check as D
from scripts.steel_v3.speed_limit import detect
from models.steel_v3 import engine as E
from pathlib import Path
import sys,time,json,gc
import numpy as np,torch
OUT=C.ROOT/"reports/steel_v3/speed_timing";RUN=C.R/"steel_v3/speed_timing"
LIMITS={"neu":(20,24),"gc10":(12,24)}
def lock(ds):
    if (OUT/ds).exists():raise FileExistsError(OUT/ds)
    z=C.load(C.ROOT/"reports/steel_v3/speed_limit9"/ds/"result.json")
    assert z["chosen"]==LIMITS[ds][0]
    files=[Path(__file__),Path(D.__file__),Path(detect.__code__.co_filename),C.ROOT/"reports/steel_v3/devices/预设.md",
           C.ROOT/"reports/steel_v3/speed_limit9"/ds/"result.json",C.ROOT/"reports/steel_v3/speed_limit9"/ds/"lock.json"]
    for s in C.SEEDS:
        folder=E.BUNDLES/"base"/f"{ds}_s{s}"
        files.append(folder/"manifest.json")
    C.lock(OUT/ds/"lock.json",files,dataset=ds,limits=LIMITS[ds],warmup=24,measurements=144,batch=1,precision="fp16",shape="original",backend="spatial",train_only_inputs=True)
def run(ds):
    doc=C.load(OUT/ds/"lock.json");C.check(doc["files"])
    inp=C.R/"steel_v3/hardware_inputs"/f"{ds}.zip"
    allrows={}
    for s in C.SEEDS:
        folder=E.BUNDLES/"base"/f"{ds}_s{s}"
        images=list(D.records(E.archive(folder),inp))
        assert len(images)==168
        for limit in doc["limits"]:
            m=E.Engine(folder,"unified","cuda:0","fp16","original",True,True,True)
            # Fixed order per seed and limit, with the first 24 reserved for warmup.
            for im in images[:24]:detect(m,im,limit)
            rows=[]
            for i,im in enumerate(images[24:],24):
                torch.cuda.synchronize()
                t=time.perf_counter_ns();out=detect(m,im,limit);torch.cuda.synchronize()
                rows.append((time.perf_counter_ns()-t)*1e-6)
                assert np.isfinite(out).all() and (np.diff(out[:,4])<=0).all()
            allrows[f"s{s}_limit{limit}"]=dict(seed=s,limit=limit,values=rows,
                median=float(np.median(rows)),p95=float(np.percentile(rows,95)),mean=float(np.mean(rows)))
            del m;gc.collect();torch.cuda.empty_cache()
            print(ds,s,limit,round(allrows[f"s{s}_limit{limit}"]["median"],4),flush=True)
    med={str(limit):dict(median=float(np.median([allrows[f"s{s}_limit{limit}"]["median"] for s in C.SEEDS])),
                         p95=float(np.median([allrows[f"s{s}_limit{limit}"]["p95"] for s in C.SEEDS])),
                         mean=float(np.median([allrows[f"s{s}_limit{limit}"]["mean"] for s in C.SEEDS])))
         for limit in doc["limits"]}
    out=OUT/ds/"result.json"
    C.save(out,dict(dataset=ds,development_only=True,protocol=doc,summary=med,individual=allrows,files=C.hashes([OUT/ds/"lock.json",*([Path(__file__)])])))
    print(ds,med,flush=True)
if __name__=="__main__":
    C.guard();D.start()
    if sys.argv[1]=="lock":lock(sys.argv[2])
    elif sys.argv[1]=="run":run(sys.argv[2])
    else:raise ValueError(sys.argv[1])
