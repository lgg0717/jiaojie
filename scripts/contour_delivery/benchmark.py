"""Paired latency audit. Each complete implementation must reproduce the table output on every image."""
from scripts.contour_delivery import package as P
from scripts.contour_delivery.package import ROOT,RUNS,OUT,Path,sys,np,torch,cv2,SEEDS,read_json,digest,put,rt,timestamp
from models.contour_fast import runtime as fast,native
from models.contour import readout,features
from models.contour.evidence import collect
from scripts.contour_nested import layout as L
from scripts.contour_gc.protocol import signed
from scripts.contour.timing import summary
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression
from time import perf_counter_ns
import platform
import gc

DIR=OUT/"latency"
PLAN=OUT/"计时与部署核验.md"
DATA=("neu","gc10")
RANDOM=20261228
WARM=24
N=144
PAIRS=(("main","r0"),("fast","r0"),("fast","main"),("off","r0"),("r0_calibrated","r0"))


def code():
    return signed([Path(__file__),PLAN,Path(P.__file__),Path(rt.__file__),Path(fast.__file__),Path(native.__file__),
        native.CPP,native.files(),native.dest()/"build.json",ROOT/"scripts/contour_delivery/compile_cpu.py",
        ROOT/"scripts/contour/timing.py",ROOT/".venv/Lib/site-packages/ultralytics/utils/nms.py",
        *[ROOT/f"models/contour/{k}.py" for k in ("readout","axis","evidence","features","tabular","forest","fusion")]])


def array(f):
    return np.column_stack((np.asarray(f["boxes"]).reshape(-1,4),f["scores"],f["classes"])).astype(np.float32)


def equal(x,y):
    assert len(x)==len(y)
    for a,b in zip(x,y,strict=True):
        np.testing.assert_array_equal(a,b)


def consistent(bundle):
    receipt=read_json(OUT/(bundle.name+".json"))
    assert receipt["exact"] and receipt["manifest"]==digest(bundle/"manifest.json")
    return receipt


@torch.inference_mode()
def audit(ds,s):
    bundle=P.folder(ds,s)
    reference=consistent(bundle)
    _,row,_,r=P.artifacts(ds,s,"best")
    assert reference["reference"]==row["files"]["predictions.json.gz"]
    fast_model=fast.FastDetector(bundle,"cuda:0",graph_batch=8)
    frames=r["frames"]
    n=boxes=sampled=0
    def execute(fs):
        ims=[P.image(ds,f["name"],"val" if ds=="neu" else "valid") for f in fs]
        x=fast_model.tensor(ims)
        plain=[array(f) for f in fs]
        direct=fast_model.detector(x)
        obs,_=collect(x,direct,fast_model.window)
        obs={k:v.cpu().numpy() for k,v in obs.items()}
        original=readout.predict(obs,rt.SPEC,fast_model.axis,fast_model.trees)
        equal(original,plain)
        g=features.describe(obs)
        mask=g["score"]>=.01
        prof,_=features.profiles(obs,g)
        fast_profiles=fast_model.fast.kernel.profiles(obs,mask)
        np.testing.assert_array_equal(prof[mask],fast_profiles)
        equal(fast_model.fast.infer(obs),plain)
        equal(fast_model.forward(x),plain)
        return len(fs),sum(map(len,plain)),int(mask.sum())
    for j in range(0,len(frames),8):
        a,b,c=execute(frames[j:j+8])
        n+=a;boxes+=b;sampled+=c
    assert n==reference["frames"] and boxes==reference["boxes"]
    assert execute(frames[:8])[0]==8
    # A tail batch must not invalidate anchors held by the graph.
    for k in (1,3,8):
        batch=fast_model.tensor([P.image(ds,f["name"],"train") for f in
            ({"name":q} for q in sorted(L.table(ds))[:k])])
        ref=rt.Detector.forward(fast_model,batch)
        equal(fast_model.forward(batch),ref)
    # Blank and threshold-edge scores in the mask cannot trigger uninitialized profiles.
    blank={k:v.cpu().numpy() for k,v in collect(batch,fast_model.detector(batch),fast_model.window)[0].items()}
    blank["native"].fill(0)
    blank["count"].fill(0)
    equal(fast_model.fast.infer(blank),readout.predict(blank,rt.SPEC,fast_model.axis,fast_model.trees))
    put(DIR/(bundle.name+"_exact.json"),dict(dataset=ds,seed=s,files=code(),manifest=reference["manifest"],
        reference=reference["reference"],images=n,boxes=boxes,profiles=sampled,profile_values=sampled*2*37*8,
        exact=True,training_tail_check=[1,3,8],gpu=torch.cuda.get_device_name(),torch=torch.__version__,opencv=cv2.__version__))
    print("exact",ds,s,n,boxes,sampled,flush=True)


def key(ds,s,device):
    assert ds in DATA and s in SEEDS and device in ("cpu","cuda:0")
    return DIR/f"{ds}_s{s}_{device.split(':')[0]}.json"


def source(ds,s):
    bundle=P.folder(ds,s)
    rec=consistent(bundle)
    exact=DIR/(bundle.name+"_exact.json")
    checked=read_json(exact)
    assert checked["files"]==code() and checked["manifest"]==rec["manifest"] and checked["exact"]
    p=RUNS/f"{ds}_r0_s{s}"
    assert read_json(p/"record.json")["best_sha256"]==digest(p/"weights/best.pt")
    return signed([exact,p/"weights/best.pt",p/"record.json",bundle/"manifest.json",*[bundle/q for q in rt.FILES],
                   L.images.MANIFEST if ds=="neu" else L.coils.FOLDS])


def plain(net,x):
    result=net(x)
    det=non_max_suppression(result,.001,.70,multi_label=True,max_det=300)
    return [p.cpu().numpy() for p in det]


def setup(ds,s,device):
    student=fast.FastDetector(P.folder(ds,s),device)
    p=RUNS/f"{ds}_r0_s{s}/weights/best.pt"
    base=load_checkpoint(p,device=torch.device(device),fuse=True)[0].float().eval().requires_grad_(False)
    assert base.model[-1].nc==len(student.names) and base.yaml["steel_architecture"]=="r0"
    runs={}
    example=torch.zeros((1,3,*rt.SHAPES[ds][1]),dtype=torch.float32,device=device)
    def runners(r0,compact,suffix):
        runs["r0"+suffix]=lambda x:plain(r0,x)
        runs["off"+suffix]=lambda x:plain(compact,x)
        runs["main"+suffix]=lambda x:readout.forward(x,compact,student.window,rt.SPEC,student.axis,student.trees)
        runs["fast"+suffix]=lambda x:student.fast.forward(x,compact(x),student.window)
        runs["r0_calibrated"+suffix]=lambda x:readout.forward(x,r0,student.window,rt.SPEC,student.axis,student.trees)
    runners(base,student.detector,"")
    if device!="cpu": runners(fast.StaticDetector(base,example),fast.StaticDetector(student.detector,example),"_graph")
    return student,runs


def traffic(ds,device):
    rng=np.random.default_rng(RANDOM)
    ids=rng.permutation(sorted(L.table(ds)))[:N+WARM].tolist()
    suffix=("","_graph") if device!="cpu" else ("",)
    names=[m+tag for tag in suffix for m in ("r0","off","main","fast","r0_calibrated")]
    return [(name,rng.permutation(names).tolist()) for name in ids]


def aggregate(data):
    runs=sorted(data[0]["ms"])
    suffix=("","_graph") if "main_graph" in runs else ("",)
    stats={k:summary([v["ms"][k] for v in data]) for k in runs}
    pairs={a+tag+"_minus_"+b+tag:summary([v["ms"][a+tag]-v["ms"][b+tag] for v in data])
           for tag in suffix for a,b in PAIRS}
    return dict(summary_ms=stats,difference_ms=pairs)


def verify(ds,s,device):
    f=key(ds,s,device)
    d=read_json(f)
    assert d["code"]==code() and d["inputs"]==source(ds,s)
    assert d["threads"]==2 and d["precision"]=="FP32" and d["batch"]==1 and d["warmup"]==WARM
    assert d["shape"]==list(rt.SHAPES[ds][1]) and d["same_output"]
    rows=d["measurements"]
    assert len(rows)==N and len(set(v["name"] for v in rows))==N
    for (name,order),row in zip(traffic(ds,device)[WARM:],rows,strict=True):
        assert row["name"]==name and row["order"]==order and set(row["ms"])==set(order)
        assert set(row["counts"])==set(order)
        assert all(np.isfinite(v) and v>0 for v in row["ms"].values())
        for k in order:
            assert row["counts"][k]==row["counts"][k.removesuffix("_graph").replace("fast","main")]
    assert all(d[k]==v for k,v in aggregate(rows).items())
    print(ds,s,device,{k:round(v["median"],3) for k,v in d["summary_ms"].items()},flush=True)


@torch.inference_mode()
def measure(ds,s,device):
    f=key(ds,s,device)
    if f.exists(): return verify(ds,s,device)
    sources=source(ds,s)
    net,runs=setup(ds,s,device)
    sync=torch.cuda.synchronize if device!="cpu" else lambda:None
    rows=[]
    start=timestamp()
    for idx,(name,order) in enumerate(traffic(ds,device)):
        x=net.tensor([P.image(ds,name,"train")])
        assert set(order)==set(runs)
        timing={};outputs={}
        for k in order:
            sync()
            a=perf_counter_ns()
            out=runs[k](x)
            sync()
            timing[k]=(perf_counter_ns()-a)*1e-6
            outputs[k]=out
        for k,v in outputs.items():
            equal(v,outputs[k.removesuffix("_graph").replace("fast","main")])
        if idx>=WARM:
            rows.append(dict(name=name,order=order,ms=timing,counts={k:len(v[0]) for k,v in outputs.items()}))
    put(f,dict(code=code(),inputs=sources,dataset=ds,seed=s,device=device,started=start,finished=timestamp(),
        device_name=platform.processor() if device=="cpu" else torch.cuda.get_device_name(),
        precision="FP32",fused=True,torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,
        batch=1,shape=rt.SHAPES[ds][1],training_images_only=True,warmup=WARM,same_output=True,measurements=rows,
        threads=torch.get_num_threads(),cv_threads=cv2.getNumThreads(),random=RANDOM,**aggregate(rows)))
    verify(ds,s,device)


def main():
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    action=sys.argv[1]
    assert action in ("audit","cpu","gpu","verify")
    for ds in ([sys.argv[2]] if len(sys.argv)>2 else DATA):
        assert ds in DATA
        for s in list(map(int,sys.argv[3:])) or SEEDS:
            if action=="audit": audit(ds,s)
            elif action=="verify":
                for dev in ("cpu","cuda:0"): verify(ds,s,dev)
            else: measure(ds,s,"cpu" if action=="cpu" else "cuda:0")
            gc.collect()
            if action in ("audit","gpu"): torch.cuda.empty_cache()


if __name__=="__main__": main()
