"""Offline batch-one benchmark. Never evaluates labels or reads arbitrary dataset directories."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",YOLO_VERBOSE="false")
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/"runs/.ultralytics"))
from models.steel_v3 import deploy as E
import numpy as np,torch,cv2,json,zipfile,time,platform,gc,subprocess,hashlib,argparse
from datetime import datetime
from importlib.metadata import version

def environment(device):
    info=dict(clock=datetime.now().astimezone().isoformat(timespec="seconds"),system=platform.platform(),
        device=device,python=sys.version.split()[0],torch=torch.__version__,cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),cpu_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads(),
        library={name:version(name) for name in ("numpy","torchvision","ultralytics","opencv-python")})
    if device.startswith("cuda"):
        p=torch.cuda.get_device_properties(device)
        info.update(gpu=p.name,memory=p.total_memory,compute_capability=[p.major,p.minor])
        try:
            info["driver"]=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,driver_version","--format=csv,noheader"],timeout=5,text=True).strip()
        except (OSError,subprocess.SubprocessError):info["driver"]=None
    return info

def start():
    assert __debug__
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def compare(a,b):
    a=np.asarray(a,np.float32).reshape(-1,6);b=np.asarray(b,np.float32).reshape(-1,6)
    x=np.maximum(a[:,None,:2],b[None,:,:2]);z=np.minimum(a[:,None,2:4],b[None,:,2:4])
    inter=(z-x).clip(0).prod(-1)
    area=lambda t:(t[:,2:4]-t[:,:2]).prod(-1)
    iou=inter/(area(a)[:,None]+area(b)[None]-inter+1e-7)
    ia=set();ib=set();match=[]
    for q in np.argsort(-iou.ravel(),kind="stable"):
        i,j=np.unravel_index(q,iou.shape)
        if iou[i,j]<.5:break
        if i in ia or j in ib:continue
        ia.add(i);ib.add(j)
        match.append([float(iou[i,j]),float(np.max(abs(a[i,:4]-b[j,:4]))),float(abs(a[i,4]-b[j,4])),int(a[i,5]!=b[j,5])])
    return dict(a=len(a),b=len(b),missing=len(a)-len(ia),extra=len(b)-len(ib),match=match)
def data_summary(v):
    return dict(median=float(np.median(v)),p95=float(np.percentile(v,95)),mean=float(np.mean(v)),count=len(v))
def errors(items):
    q=np.array([p for a in items for p in a["match"]],float).reshape(-1,4)
    return dict(frames=len(items),reference=sum(a["a"] for a in items),current=sum(a["b"] for a in items),matched=len(q),
        missing=sum(a["missing"] for a in items),extra=sum(a["extra"] for a in items),
        different_class=int(q[:,3].sum()),max_xyxy_pixels=float(q[:,1].max(initial=0)),
        max_score=float(q[:,2].max(initial=0)),mean_iou=float(q[:,0].mean()) if len(q) else None)
def write(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
def synthetic(ds):
    h,w=E.CONFIGS[ds][0]
    rng=np.random.default_rng(70633)
    for i in range(3):
        y,x=np.indices((h,w))
        r=111+12*np.sin(x/7+i)+10*np.cos(y/17)+rng.normal(0,9,(h,w))
        r[np.abs((x/w-.3-.2*i)-np.sin(y/h*6)*.009)<.013]-=65
        if i==1:r[abs(y/h-.44)<.035]+=48
        yield np.repeat(r.clip(0,255).astype(np.uint8)[...,None],3,-1)

def records(m,p):
    assert p.is_file() and E.digest(p)==m["input_checksum"],"Training-only input checksum mismatch"
    with zipfile.ZipFile(p) as z:
        assert len(z.infolist())==168
        for j in range(168):
            item=z.getinfo(f"{j:03d}.jpg")
            assert item.file_size<8*1024*1024
            im=cv2.imdecode(np.frombuffer(z.read(item),np.uint8),cv2.IMREAD_COLOR)
            assert im.shape==(*E.CONFIGS[m["dataset"]][0],3)
            yield im

@torch.inference_mode()
def smoke(folder,mode,fast,shape,spatial,device):
    meta=E.archive(folder)
    results={}
    for v in meta["variants"]:
        model=E.Engine(folder,v,device,mode,shape,fast,device.startswith("cuda"),spatial)
        rows=[]
        for img in synthetic(meta["dataset"]):
            y=model.predict(img,.01)
            assert y.shape[1]==6 and np.isfinite(y).all() and (np.diff(y[:,4])<=0).all()
            rows.append(y.tolist())
        results[v]=rows
        del model
    return results

@torch.inference_mode()
def bench(folder,inputs,shape,fast,spatial,device,precisions,only=None):
    meta=E.archive(folder)
    gpu=device.startswith("cuda")
    methods=meta["variants"] if only is None else only
    engines={};mem={};mode_info={}
    def sync():
        if gpu:torch.cuda.synchronize()
    for kind in methods:
        for prec in precisions:
            tag=kind+"_"+prec
            if gpu:
                sync();torch.cuda.reset_peak_memory_stats();low=torch.cuda.memory_allocated()
            engines[tag]=m=E.Engine(folder,kind,device,prec,shape,fast,gpu,spatial and prec=="fp16")
            seed_frame=next(synthetic(meta["dataset"]))
            m.predict(seed_frame,.25);sync()
            if gpu:
                mem[tag]=dict(initial_live_bytes=low,peak_increment_bytes=torch.cuda.max_memory_allocated()-low,
                        live_increment_bytes=torch.cuda.memory_allocated()-low,max_runtime_extra_bytes=0)
            mode_info[tag]=dict(graph=m.graph is not None,custom_depthwise=m.spatial,precision=prec)
    rng=np.random.default_rng(20261231+meta["seed"])
    def millis(t0):
        sync()
        return (time.perf_counter_ns()-t0)*1e-6
    rows=[];err={v:[] for v in methods};fingerprints={}
    for i,im in enumerate(records(meta,inputs)):
        f={};orders=rng.permutation(list(engines)).tolist()
        for tag in orders:
            m=engines[tag]
            if gpu:
                sync()
                torch.cuda.reset_peak_memory_stats()
                idle=torch.cuda.memory_allocated()
            x=m.tensor(im)
            sync();t=time.perf_counter_ns();y=m.forward(x);front=millis(t)
            t=time.perf_counter_ns();r=m.original(m.postprocess(y,x),.25);post=millis(t)
            t=time.perf_counter_ns();z=m.predict(im,.25);end=millis(t)
            if gpu:
                extra=torch.cuda.max_memory_allocated()-idle
                info=mem[tag]
                info["max_runtime_extra_bytes"]=max(extra,info["max_runtime_extra_bytes"])
                info["peak_increment_bytes"]=max(info["peak_increment_bytes"],info["live_increment_bytes"]+extra)
            assert np.isfinite(z).all() and (np.diff(z[:,4])<=0).all()
            np.testing.assert_array_equal(z,r)
            f[tag]=dict(front=front,post=post,total=end,n=len(z))
            if i>=24:fingerprints.setdefault(tag,[]).append(z.tolist())
        if i>=24:
            rows.append(dict(index=i,order=orders,timing=f))
            if len(precisions)==2:
                for v in methods:
                    err[v].append(compare(fingerprints[v+"_fp32"][-1],fingerprints[v+"_fp16"][-1]))
    assert len(rows)==144
    aggregate={tag:{q:data_summary([row["timing"][tag][q] for row in rows]) for q in ("front","post","total")} for tag in engines}
    return dict(input_sha256=meta["input_checksum"],bundle=E.digest(folder/"manifest.json"),dataset=meta["dataset"],shape=shape,
          seed=meta["seed"],real_training_image_only=True,canvas=list(m.hw),precision_info=mode_info,
          batch=1,warmup=24,measurements=rows,fast=fast,per_engine_memory=mem,output=fingerprints,
          fp16_discrepancies={k:errors(v) for k,v in err.items() if v},timing=aggregate)

def summarize(paths):
    reports=[json.loads(p.read_text("utf8")) for p in paths]
    assert [r["seed"] for r in reports]==[42,43,44]
    a=reports[0]
    for r in reports:
        assert all(a[k]==r[k] for k in ("dataset","canvas","shape","input_sha256","precision_info","fast","batch","warmup"))
        assert len(r["measurements"])==144
        for tag in r["timing"]:
            for task in ("front","post","total"):
                series=[x["timing"][tag][task] for x in r["measurements"]]
                assert min(series)>0 and r["timing"][tag][task]==data_summary(series)
    timings={tag:{t:{q:float(np.median([r["timing"][tag][t][q] for r in reports])) for q in ("median","p95","mean")}
             for t in ("front","post","total")} for tag in a["timing"]}
    mem={tag:max(r["per_engine_memory"][tag]["peak_increment_bytes"] for r in reports) for tag in a["per_engine_memory"]}
    return dict(dataset=a["dataset"],canvas=a["canvas"],timing=timings,peak_increment_bytes=mem,
          seed_diagnostics=[r["fp16_discrepancies"] for r in reports],receipts={p.name:E.digest(p) for p in paths})

def compare_devices(current,reference):
    a=json.loads(reference.read_text("utf8"))
    for k in ("input_sha256","bundle","dataset","seed","canvas","fast","precision_info"):
        if a[k]!=current[k]:raise ValueError("Benchmark mismatch in "+k)
    return {tag:errors([compare(u,v) for u,v in zip(a["output"][tag],current["output"][tag],strict=True)]) for tag in a["output"]}

def source_hashes():
    return {p.relative_to(ROOT).as_posix():E.digest(p) for p in
            [Path(__file__).resolve(),Path(E.__file__).resolve(),
             *[ROOT/q for q in ("models/steel_v2/depth.cu","models/steel_v2/fast.cpp",
                "models/steel_v2/compiler.py","models/steel_v2/runtime.py","models/steel_v2/spatial.py",
                "models/steel_unified/encoder.cpp","models/steel_unified/measure.cpp",
                "models/steel_unified/native.py","models/steel_unified/runtime.py","models/steel_v3/gain.py")]]}

def main():
    start()
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("check","time"))
    parser.add_argument("--dataset",required=True,choices=("neu","gc10"))
    parser.add_argument("--version",default="base")
    parser.add_argument("--shape",choices=("square","original"),default="square")
    parser.add_argument("--backend",choices=("reference","native","spatial"),default="reference")
    parser.add_argument("--device",choices=("cpu","cuda:0"),default="cuda:0")
    parser.add_argument("--require-4060-ti",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--inputs",type=Path,default=ROOT/"runs/steel_v3/hardware_inputs")
    parser.add_argument("--compare",type=Path)
    args=parser.parse_args()
    assert Path(args.version).name==args.version and args.version not in (".","..")
    env=environment(args.device)
    actual=source_hashes()
    if args.compare:
        first=json.loads((args.compare/"environment.json").read_text("utf8"))
        if first["code"]!=actual or first["input_shape"]!=args.shape or first["backend"]!=args.backend:
            raise ValueError("Code, backend or input differs between devices")
        if first["version"]!=args.version or first["task"]!=args.task:
            raise ValueError("The comparison must use the same task and model")
    if args.require_4060_ti and "4060 ti" not in env.get("gpu","").lower():
        raise RuntimeError("Expected an RTX 4060 Ti. This machine does not qualify.")
    ds=args.dataset
    fast=args.backend!="reference";spatial=args.backend=="spatial"
    if fast:E.UN.compile_ext()
    if args.task=="time" and args.device=="cpu":raise ValueError("GPU timing requires CUDA; CPU supports check.")
    out=args.out
    if (out/"environment.json").exists():raise FileExistsError("Use an empty output directory")
    write(out/"environment.json",dict(**env,version=args.version,backend=args.backend,task=args.task,
         input_shape=args.shape,algorithm_file=E.digest(Path(E.__file__)),benchmark=E.digest(__file__),code=actual))
    paths=[]
    for s in (42,43,44):
        folder=E.BUNDLES/args.version/f"{ds}_s{s}"
        p=out/f"{ds}_{s}.json";paths.append(p)
        if args.task=="check":
            z=smoke(folder,"fp32",fast,args.shape,False,args.device)
            print(ds,s,"synthetic",list(z),flush=True)
        else:
            z=bench(folder,args.inputs/f"{ds}.zip",args.shape,fast,spatial,args.device,("fp32","fp16"))
            if args.compare:z["cross_device"]=compare_devices(z,args.compare/p.name)
            print(ds,s,{k:round(q["total"]["median"],3) for k,q in z["timing"].items()},flush=True)
        write(p,z)
        del z;gc.collect()
        if args.device.startswith("cuda"):torch.cuda.empty_cache()
    if args.task=="time":write(out/"summary.json",summarize(paths))
if __name__=="__main__":main()
