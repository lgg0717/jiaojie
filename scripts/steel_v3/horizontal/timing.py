"""Time all primary models together on the same locked set of training frames."""
from .evaluate import *
from scripts.steel_v3 import bench
from models.steel_v3 import deploy as D
import time
import gc
import thop

MODELS=ARMS[:-1]
TIMES=WORK/"timing"


def size(d,a):
    if a in HIST:
        row,=[r for r in B.read_csv(B.OUT/"sizes.csv") if r["ds"]==d and r["arm"]==a]
        n=int(row["params"])
        return dict(params=n,gflops=float(row["gflops"]),both_params=n,both_gflops=float(row["gflops"]))
    p=weight(d,"best",a,42)
    n=net_at(p,d,a,"cpu",False)
    def profile(net):
        params=sum(v.numel() for v in net.parameters())
        macs,_=thop.profile(net,inputs=(torch.zeros(1,3,640,640),),verbose=False)
        return params,2*macs/1e9
    total,flops=profile(n)
    active,total_flops=total,flops
    if a=="v26":
        single=net_at(p,d,a,"cpu",False)
        single.model[-1].fuse()   # drop only unused branch, keep every BN for THOP
        active,total_flops=profile(single)
        assert active<total and total_flops<flops
    return dict(params=active,gflops=total_flops,both_params=total,both_gflops=flops)


class MixedLight:
    def __init__(self,net):
        self.net=net.half().to(memory_format=torch.channels_last)
        h=net.model[-1]
        h.dfl.float()
        # Keep DFL, sigmoid and the box decode at the same precision as the other detectors.
        for m in [*h.scale,h.cv3]:
            m.register_forward_hook(lambda module,inputs,output:output.float())
        h.shape=None

    def __call__(self,x):
        return self.net(x.to(dtype=torch.float16,memory_format=torch.channels_last))[0].float().contiguous()


def instance(folder,d,a,s):
    kind={"S":"student","D3":"gain"}.get(a,"r0")
    engine=D.Engine(folder,kind,"cuda:0","fp16","square",False,False,False)
    if a not in HIST:
        net=net_at(weight(d,"best",a,s),d,a)
        engine.compute=MixedLight(net) if a=="light" else D.V.Decoded(net,"mixed")
    engine.image.copy_(engine.rgb)
    engine.pre,engine.prepared=D.capture(engine._prepare,(),engine.device)
    engine.graph,engine.decoded=D.capture(engine._forward,(engine.inp,),engine.device)
    assert engine.decoded.shape==(1,4+len(C.NAMES[d]),8400)
    return engine


@torch.inference_mode()
def run(d,s):
    folder=D.BUNDLES/"gain"/f"{d}_s{s}"
    inputs=WORK.parent/"hardware_inputs"/f"{d}.zip"
    meta=D.archive(folder)
    assert meta["seed"]==s and meta["dataset"]==d and s in C.SEEDS
    for a,k in (("R0","r0"),("S","student")):
        assert meta["source"][k]==C.sha(weight(d,"best",a,s))
    assert meta["source"]["gain"]==C.sha(T.receipt(d,None,s,"gain").with_suffix(".npz"))
    deps=[LOCK,Path(__file__),Path(D.__file__),Path(bench.__file__),folder/"manifest.json",inputs,
          *[folder/p for p in ("r0.npz","detector.npz","gain.npz")],
          *[weight(d,"best",a,s) for a in METHODS]]
    engines={a:instance(folder,d,a,s) for a in MODELS}
    rng=np.random.default_rng(20261231+s)
    def sync():
        torch.cuda.synchronize()
    rows=[]
    for i,img in enumerate(bench.records(meta,inputs)):
        row={"index":i}
        order=rng.permutation(MODELS).tolist()
        row["order"]=order
        for a in order:
            m=engines[a]
            sync()
            t=time.perf_counter_ns()
            out=m.predict(img,.25)
            sync()
            elapsed=(time.perf_counter_ns()-t)*1e-6
            assert np.isfinite(out).all() and (np.diff(out[:,4])<=0).all()
            row[a]=elapsed
        if i>=24:
            rows.append(row)
    assert len(rows)==144
    stats={a:bench.data_summary([r[a] for r in rows]) for a in MODELS}
    # Measure square inference AP outside the timing loop. The two canvases share the same active image size.
    ref=archive(d,"best","R0",s)
    sq=D.settings(d,"square")[2]
    lo=C.WINDOW[d]
    assert tuple(np.subtract(sq[2:],sq[:2]))==tuple(np.subtract(lo[2:],lo[:2]))
    shift=np.asarray([lo[0]-sq[0],lo[1]-sq[1]]*2,dtype=np.float32)
    data={a:[] for a in MODELS}
    for f in ref["frames"]:
        img=A.get(d,f["name"])
        for a,m in engines.items():
            x=m.tensor(img)
            y=m.forward(x)
            z=m.postprocess(y,x).copy()
            z[:,:4]+=shift
            data[a].append(z)
    for a in MODELS:
        rec=S.from_rows(ref,data[a],"timing",a,"square")
        stats[a]["square"]=measure(rec)
    path=TIMES/d/f"s{s}.json"
    C.save(path,dict(ds=d,seed=s,measured=C.stamp(),canvas="640 square",precision="fp16 with fp32 decoding",
        pipeline="from in-memory BGR through common NMS, threshold .25 and inverse geometry",batch=1,
        warmup=24,frames=len(rows),graph=True,custom_spatial=False,measurements=rows,statistics=stats,
        gpu=torch.cuda.get_device_name(),files=C.hashes(deps)))
    print(C.stamp(),d,s,{k:round(v["median"],3) for k,v in stats.items()},flush=True)


def main():
    check()
    bench.start()
    table=[]
    deps=[Path(__file__),B.OUT/"sizes.csv"]
    for ds in sys.argv[1:] or DATASETS:
        assert ds in DATASETS
        assert splits(ds)==C.load(LOCK)["split_checks"][ds]
        samples=[]
        for s in C.SEEDS:
            p=TIMES/ds/f"s{s}.json"
            if not p.exists():
                run(ds,s)
                gc.collect()
                torch.cuda.empty_cache()
            t=C.load(p)
            C.check(t["files"])
            assert t["frames"]==144 and t["seed"]==s
            samples.append(t["statistics"])
            deps.append(p)
        for a in MODELS:
            table.append(dict(ds=ds,arm=a,**size(ds,a),
                p50_ms=np.median([z[a]["median"] for z in samples]),p95_ms=np.median([z[a]["p95"] for z in samples]),
                square_slender=np.mean([z[a]["square"]["slender"] for z in samples]),
                square_all=np.mean([z[a]["square"]["all"] for z in samples])))
    if not sys.argv[1:]:
        B.save_csv(OUT/"timing.csv",table)
        C.save(OUT/"timing.json",dict(files=C.hashes([*deps,OUT/"timing.csv"]),seeds=C.SEEDS,variants=MODELS))
    else:
        print(table)


if __name__=="__main__":
    main()
