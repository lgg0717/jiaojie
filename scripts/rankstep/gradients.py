"""Fit only on the original calibration partition, gradients of real train images at initialization."""
import os,sys,io,csv,hashlib,json,random,time
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import cv2,numpy as np,torch
from scripts.transverse.prepare import load_initial,new_model,verify_model,state_hash,DEFAULT_CFG,make_criterion
from scripts.subspace.sample import sample_set,read_images
from models.rankstep.metric import KEYS,WIDTHS,MODES,tensors,calibrate,moment,pack,factors,rotate
ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/"runs"
REPORT=ROOT/"reports/rankstep"
WORK=RUNS/"rankstep"
LOCK=REPORT/"calibration_lock.json"
DATA=("neu","gc10")
SEEDS=(42,43,44)
def now():return datetime.now().astimezone().isoformat(timespec="seconds")
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def put(p,z):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open("xb")as f:f.write(z)
def serial(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()

def init(ds,s):
    assert ds in DATA and s in SEEDS
    f,meta=load_initial(f"tv_{ds}_ordinary_s{s}")
    nc=6 if ds=="neu"else 10
    assert meta["parent"]==f"runs/{ds}_r0_s{s}/weights/best.pt"
    n=new_model(nc,True)
    n.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
    assert state_hash(n)==meta["initial_state_sha256"]and meta["parameters"]==verify_model(n,nc,True)
    n.args=deepcopy(DEFAULT_CFG)
    native=make_criterion(n,"span")
    n.eval().requires_grad_(False)
    ps=tensors(n)
    for p in ps:p.requires_grad_(True)
    return n,native,ps,meta

def batch_gradients(x,t,thin,n,base,ps):
    mask=(t[:,:,3:]>0).all(-1)
    lab=t[mask]
    batch=dict(img=x,batch_idx=mask.nonzero()[:,0].float(),cls=lab[:,:1],bboxes=lab[:,1:]/640.)
    values=[]
    def capture(m,args):
        values.append((args[1],args[3],args[4].detach().sum(-1),args[5].detach()))
    hook=base.bbox_loss.register_forward_pre_hook(capture)
    try:
        y=base.parse_output(n(x))
        (fg,ids,boxes,_,steps),native,_=base.get_assigned_targets_and_loss(y,batch)
    finally:
        hook.remove()
    assert len(values)==1
    pred,target,q,den=values[0]
    row,col=fg.nonzero(as_tuple=True)
    gt=ids[row,col].long()
    assert mask[row,gt].all()
    ext=boxes[row,col,2:]-boxes[row,col,:2]
    torch.testing.assert_close(ext,t[row,gt,3:],rtol=2.e-5,atol=2.e-4)
    take=thin[row,gt]&(q[row,col]>0)
    idx=row[take];j=col[take]
    h=target[idx,j];p=pred[idx,j]
    assert ((h[:,2:]-h[:,:2])>0.).all()
    z=(torch.minimum(h[:,2:],p[:,2:])-torch.maximum(h[:,:2],p[:,:2])).clamp_min(0.)
    u=(h[:,2:]-h[:,:2])+(p[:,2:]-p[:,:2])-z
    loss=1-z/u.clamp_min(1.e-9)
    along=ext[take].argmax(1)
    r=torch.arange(len(idx))
    weight=q[idx,j]/den
    side=(weight*loss[r,1-along]).sum()
    body=(weight*loss[r,along]).sum()
    # Classification and pre-head feature matching have no paths through these six layers.
    all_reg=native[0]+native[2]
    objectives=(all_reg,side,body)
    grads=[pack(torch.autograd.grad(a,ps,retain_graph=k!=2))for k,a in enumerate(objectives)]
    assert all(torch.isfinite(z).all()for g in grads for z in g)
    info=dict(samples=len(x),targets=int(mask.sum()),slender=int(thin.sum()),cells=int(fg.sum()),thin=int(take.sum()),
              mass=float(weight.sum()),ordinary=float(all_reg.detach()),cross=float(side.detach()),along=float(body.detach()))
    return grads,info

def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

def example():
    n,native,ps,meta=init("neu",42)
    x,t,g=next(read_images("neu",sample_set("neu")[0][:4]))
    grads,info=batch_gradients(x,t,g,n,native,ps)
    m=moment(grads)
    for mode in MODES:
        op=factors(calibrate(m,mode))
        assert torch.isfinite(op).all()
    assert state_hash(n)==meta["initial_state_sha256"]
    print("4 training images, three gradients, no updates",info["cells"],info["thin"],m.shape,flush=True)


def signature():
    paths=[Path(__file__),ROOT/"models/rankstep/metric.py",REPORT/"校准预设.md",REPORT/"方法推导.md",
           ROOT/"scripts/rankstep/unit.py",ROOT/"scripts/rankstep/score.py",ROOT/"scripts/subspace/sample.py",
           ROOT/"models/regression.py",ROOT/"scripts/transverse/prepare.py",ROOT/"scripts/edge_init.py"]
    for ds in DATA:
        for part in sample_set(ds):
            for p,_,_ in part:
                paths.append(p)
                label=p.parents[2]/"labels/train"/(p.stem+".txt")
                if label.exists():paths.append(label)
        for s in SEEDS:
            p=RUNS/f"transverse/initial/tv_{ds}_ordinary_s{s}"
            paths.extend((p/"initial.pt",p/"summary.json"))
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}

def held_cos(grads,op):
    from models.rankstep.metric import power
    base=[tuple(g.double()for g in pair)for pair in grads]
    g=rotate(base[0],op)
    a=power(base[0]);b=power(g)
    assert torch.allclose(a,b,atol=1.e-24,rtol=1.e-10)
    return torch.stack([sum((x*y).sum((-1,-2)) for x,y in zip(pair,g)) for pair in base])

def collect(ds,s):
    from scripts.rankstep.unit import verify
    started=now();tick=time.perf_counter()
    assert digest(LOCK) and read(LOCK)["files"]==signature()
    if s!=42:assert read(REPORT/"result42.json")["eligible"]
    folder=WORK/f"{ds}_{s}"
    assert not folder.exists(),folder
    folder.mkdir(parents=True)
    n,base,ps,meta=init(ds,s)
    arrays={};records=[];hold=[];check=[]
    learn=torch.zeros((3,3,2,640,4,4),dtype=torch.float64)
    log=folder/"progress.log"
    parts=sample_set(ds)
    for k,part in enumerate(parts):
        for i,(x,t,g) in enumerate(read_images(ds,part,batch=4)):
            grads,info=batch_gradients(x,t,g,n,base,ps)
            m=moment(grads)
            if i==0:
                for d in (0,1):arrays[f"first_{k}_{d}"]=torch.stack([z[d]for z in grads]).numpy()
            if k==0:
                learn.add_(m)
            else:
                hold.append(m)
                check.append(torch.stack([held_cos(grads,ops[v])for v in MODES]))
            records.append(dict(part=k,batch=i,**info))
            if i==0 or (i+1)%8==0:
                with log.open("a",encoding="utf8")as stream:
                    print(now(),ds,s,"fit"if k==0 else"held",i+1,"/",len(part)//4,file=stream)
        if k==0:
            ops={v:factors(calibrate(learn,v))for v in MODES}
            for v,f in ops.items():arrays[v]=f.numpy()
        assert state_hash(n)==meta["initial_state_sha256"]
    assert len(hold)==16 and len(records)==64
    arrays.update(fit=learn.numpy(),held=torch.stack(hold).numpy(),dots=torch.stack(check).numpy())
    dest=folder/"products.npz"
    with dest.open('xb')as f:np.savez_compressed(f,**arrays)
    record=dict(ds=ds,seed=s,lock=digest(LOCK),init=meta["initial_state_sha256"],parent=meta["parent_sha256"],
                products=digest(dest),names=[[p.name for p,_,_ in part]for part in parts],
                sources=[[str(k)for p,_,k in part]for part in parts],batches=records,
                started=started,seconds=time.perf_counter()-tick,complete=now())
    assert not set(record["sources"][0]).intersection(record["sources"][1])
    put(folder/"capture.json",serial(record))
    print(ds,s,now(),"gradient records",len(records),record["products"],flush=True)

def run(action):
    from scripts.rankstep.unit import verify
    configure()
    if action=="unit":
        example();print(verify());return
    if action=="lock":
        assert not WORK.exists()
        put(LOCK,serial(dict(when=now(),files=signature(),seeds=SEEDS,roles=MODES,torch=str(torch.__version__),
                             numerical=verify(),calibration=192,held=64,training_only=True,test=False)))
        print(digest(LOCK));return
    for code in DATA:
        for seed in SEEDS:
            if action==code+str(seed):collect(code,seed);return
    raise ValueError(action)
if __name__=="__main__":run(sys.argv[1])
