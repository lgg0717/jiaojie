"""Train an in-head, class-independent decoder from grouped development-training folds."""
from scripts.steel_v2 import common as C
from models.steel_v3 import phase_decode as D
import numpy as np
from scipy.special import expit,logit
import torch,sys
from pathlib import Path
from scripts.metrics import groups

OUT=C.ROOT/"reports/steel_v3/phase"
RUN=C.R/"steel_v3/phase"
NEU=OUT/"lock.json"
PLAN=OUT/"预设.md"
KINDS=D.KINDS
VIEWS=("original","fliplr")

def paths(ds,k):
    tag="all" if k is None else f"hold{k}"
    return RUN/ds/(tag+".npz"),OUT/ds/(tag+".json")

def sources(ds,k):
    assert ds in C.NAMES and k in (None,0,1,2)
    folds=[j for j in range(3) if j!=k]
    for j in folds:
        for v in VIEWS:
            if k is None:yield (ds,j,"student",v,None)
            else:yield (ds,j,"inner",v,3-j-k)

def obs(ds,j,mode,v,i):
    return C.training_obs(ds,j,mode,v,keys=("count","native","scores","boxes","stride","dfl","window"),inner=i)

def gather(ds,k):
    rows=[];files=[];seen=set()
    for spec in sources(ds,k):
        _,j,mode,v,i=spec
        names,o,path=obs(*spec);files.append(path)
        y=C.labels(ds,names,v=="fliplr")
        for f,n in enumerate(names):
            assert (n,v) not in seen
            seen.add((n,v))
            ann=y[f]
            ids=np.r_[0:32,128:128+min(12,o["count"][f])]
            prob=o["scores"][f,ids].max(-1)
            valid=prob>=.005
            ids=ids[valid];prob=prob[valid]
            if not len(ids): continue
            pred=o["scores"][f,ids].argmax(-1)
            box=o["boxes"][f,ids]
            gt=np.asarray(ann["truth"],np.float32).reshape(-1,4)
            classes=np.asarray(ann["targets"]).reshape(-1,5)[:,0]
            slender=groups(ann)["slender"]
            if len(classes):
                iou=C.iou(gt,box)*(classes[:,None]==pred[None])
                best=iou.argmax(0);over=iou.max(0)
                target=gt[best];thin=slender[best]&(over>0)
            else:
                target=np.zeros_like(box);thin=np.zeros(len(ids),bool);over=thin.astype(np.float32)
            w=np.where(ids<128,.10,1.)
            rows.append(dict(dfl=o["dfl"][f,ids],step=o["stride"][f,ids,None],p=prob[:,None],box=box,gt=target,
                          w=w,iou=over,thin=thin))
    table=C.load(C.FOLDS[ds])["images"]
    included={n for n,q in table.items() if q["fold"]!=k}
    assert seen=={(n,v) for n in included for v in VIEWS}
    if k is not None:
        key="cluster" if ds=="neu" else "coil"
        assert {table[n][key] for n in included}.isdisjoint({t[key] for t in table.values() if t["fold"]==k})
    arrays={name:np.concatenate([r[name] for r in rows]) for name in rows[0]}
    return arrays,dict(files=C.hashes(files),rows=len(arrays["p"]),images=len(included),views=VIEWS,
                       minimum_overlap45=int((arrays["iou"]>=.45).sum()),top_raw=32,top_native=12)

def design(ds,data,kind):
    a=[];b=[]
    for j in range(0,len(data["p"]),2048):
        t=[torch.as_tensor(data[q][j:j+2048],dtype=torch.float32) for q in ("box","dfl","step","p")]
        z,v=D.basis(*t,torch.tensor(C.WINDOW[ds],dtype=torch.float32),kind)
        a.append(z.numpy());b.append(v.numpy())
    return np.concatenate(a),np.concatenate(b)

def moments(x,w,l2):
    reg=np.full(x.shape[-1],w.sum()*l2)
    reg[0]*=.02
    return np.diag(reg)

def fit_pos(data,a):
    valid=data["iou"]>=.45
    box=data["box"][valid]
    wh=box[:,2:]-box[:,:2]
    y=((data["gt"][valid]-box)/np.column_stack((wh,-wh))).clip(-.18,.18).ravel().astype(float)
    w=np.repeat(data["w"][valid]*(1+data["thin"][valid].astype(float)),4)
    x=a[valid].reshape(-1,a.shape[-1]).astype(float)
    reg=moments(x,w,.0005)
    b=np.zeros(x.shape[-1])
    for _ in range(10):
        wt=w*np.minimum(1,.04/np.maximum(1e-10,abs(y-x@b)))
        b=np.linalg.solve(x.T@(x*wt[:,None])+reg,x.T@(wt*y))
    return b.astype(np.float32)

def score_target(data,a,shift):
    box=D.move(*[torch.as_tensor(q) for q in (data["box"],a,shift,data["p"])]).numpy()
    gt=data["gt"]
    intersection=(np.minimum(gt[:,2:],box[:,2:])-np.maximum(gt[:,:2],box[:,:2])).clip(0).prod(1)
    areas=(gt[:,2:]-gt[:,:2]).prod(1)+(box[:,2:]-box[:,:2]).prod(1)
    overlap=np.where(data["iou"]>0,intersection/(areas-intersection+1e-7),0.)
    hits=overlap[:,None]>=np.linspace(.50,.95,10,dtype=np.float32)
    return .25*hits[:,0]+.75*hits.mean(1)

def fit_score(data,x,hits,cost):
    # Fractional labels. Only a hit on an annotated long defect has extra positive mass.
    positive=hits*(1+cost*data["thin"])
    negative=1-hits
    wt=data["w"]*(positive+negative)
    y=positive/(positive+negative)
    base=logit(data["p"][:,0].astype(float).clip(1e-6,1-1e-6))
    reg=moments(x,wt,.0003)
    x=x.astype(float);b=np.zeros(x.shape[-1])
    for _ in range(12):
        p=expit(base+x@b)
        grad=x.T@(wt*(p-y))+reg@b
        hess=x.T@(x*(wt*p*(1-p))[:,None])+reg
        step=np.linalg.solve(hess,grad)
        b-=step*min(1.,2./max(np.max(abs(x@step)),1e-12))
    return b.astype(np.float32)

def coeff(data,a,q,neutral=False):
    shift=fit_pos(data,a)
    y=score_target(data,a,shift)
    score=fit_score(data,q,y,0 if neutral else 3)
    return shift,score

def train(ds,k):
    gate(ds)
    data,m=gather(ds,k)
    bank={}
    for kind in KINDS:
        a,q=design(ds,data,kind)
        u,v=coeff(data,a,q)
        bank[kind+"_move"]=u; bank[kind+"_score"]=v
        if kind=="residual":bank["neutral_score"]=coeff(data,a,q,True)[1]
        del a,q
    assert all(np.isfinite(v).all() for v in bank.values())
    p,t=paths(ds,k)
    C.save_np(p,**bank)
    C.save(t,dict(lock=C.sha(NEU),dataset=ds,holdout=k,coefficients=C.sha(p),train=m,
             shape={name:list(v.shape) for name,v in bank.items()},only_training=True))
    print(ds,k,m["rows"],m["images"],C.sha(p),flush=True)

def decoder(ds,k,arm,device="cpu"):
    p,t=paths(ds,k)
    rec=C.load(t)
    assert rec["coefficients"]==C.sha(p) and rec["lock"]==C.sha(NEU)
    assert rec["dataset"]==ds and rec["holdout"]==k
    kind=arm if arm in KINDS else "residual"
    with np.load(p,allow_pickle=False) as z:
        return D.Decode(arm,z[kind+"_move"],z[("neutral" if arm=="neutral" else kind)+"_score"],C.WINDOW[ds]).eval().to(device)

def gate(ds):
    assert ds in C.NAMES
    C.check(C.load(NEU)["files"])
    if ds=="gc10":
        assert C.load(OUT/"neu/formal.json")["advance_gc10"]
        C.check(C.load(OUT/"gc10/pre.json")["files"])

def probe(device):
    torch.manual_seed(912)
    m=torch.linspace(0,15,9001,dtype=torch.float64,device=device)
    bins=torch.arange(16,device=device)
    clean=(1-(m[:,None]-bins).abs()).relu()
    mu,s,t=D.spread(clean,"residual")
    torch.testing.assert_close(mu,m,rtol=0,atol=1e-12)
    assert max(s.max(),t.abs().max())<1e-6
    random=torch.randn(4000,16,dtype=torch.float64,device=device).softmax(-1)
    mu,s,t=D.spread(random,"residual")
    floor=mu.frac()*(1-mu.frac())
    torch.testing.assert_close(s.square(),((bins-mu[:,None]).square()*random).sum(-1)-floor,rtol=0,atol=1e-11)
    a,b,c=D.spread(random.flip(-1),"residual")
    torch.testing.assert_close(a,15-mu);torch.testing.assert_close(b,s);torch.testing.assert_close(c,-t)
    n=21*4
    box=torch.rand(2,n,4,device=device)*150+20
    box[...,2:]+=box[...,:2]
    step=torch.full((1,n,1),16.,device=device)
    probs=torch.rand(2,n,4,16,device=device).softmax(-1)
    p=torch.rand(2,n,1,device=device)
    window=torch.tensor(C.WINDOW["neu"],device=device,dtype=torch.float32)
    for kind in KINDS:
        x,q=D.basis(box,probs,step,p,window,kind)
        idx=[1,0,3,2]
        xt,qt=D.basis(box[...,idx],probs[...,idx,:],step,p,window,kind)
        torch.testing.assert_close(x[...,idx,:],xt)
        torch.testing.assert_close(q,qt)
        assert x.shape==(2,n,4,42) and q.shape==(2,n,53)
    print("synthetic",device,"OK",x.shape,q.shape,flush=True)

def lock():
    files=[PLAN,OUT.parent/"分布解码查新.md",OUT.parent/"neu_geometry.json",Path(__file__),Path(C.__file__),Path(D.__file__),
        C.ROOT/"scripts/steel_v3/phase_screen.py",C.ROOT/"scripts/metrics.py",C.ROOT/"scripts/bootstrap.py",
        C.ROOT/"scripts/contour_nested/score.py",C.ROOT/"scripts/contour_nested/layout.py",
        C.ROOT/"scripts/crossfit/capture.py",C.ROOT/"reports/protocol/R0五种子比较预设.md",
        C.ROOT/".venv/Lib/site-packages/ultralytics/utils/nms.py",C.ROOT/"configs/neu.yaml",C.FOLDS["neu"]]
    for k in range(3):
        for mode in ("inner","student"):
            d=C.R/f"nested_neu_{mode}{k}"
            files.extend([d/p for p in ("record.json","membership.json","weights/last.pt")])
    C.lock(NEU,files,methods=D.ARMS,train_only=True,outer=[0,1,2],formal_seeds=C.SEEDS)
if __name__=="__main__":
    C.guard();torch.set_num_threads(2)
    arg=sys.argv[1]
    if arg=="probe":
        for device in ("cpu","cuda:0"):probe(device)
    elif arg=="lock":lock()
    elif arg in ("nested","full","replay"):
        ds=sys.argv[2]
        if arg=="full":assert C.load(OUT/ds/"screen.json")["advance"]
        for k in ([None] if arg=="full" else [0,1,2]):
            if arg=="replay":assert paths(ds,k)[1].is_file()
            train(ds,k)
    else:raise ValueError(arg)
