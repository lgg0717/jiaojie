"""Same artificial side perturbations and last-epoch axis network as NEU, in the GC10 content rectangle."""
from scripts.contour_gc import partition as part, protocol as p
from scripts.contour_gc.protocol import (SEEDS,ROOT,RUNS,DATA,OUT,REF,DOC,SIZE,HW,SHAPE,WINDOW,
                                         digest,read_json,put,signed,Path,sys,np,yaml)
from scripts.crossfit import axis_train as at
from scripts.train import torch,timestamp
from scripts.contour import budget
from models.contour import readout
from models.contour.features import SIGN,take_axis,wh4,profiles
from unittest.mock import patch
import cv2,time

LOCK=OUT/"prior_lock.json"
BANK=RUNS/"contour_gc_priors"
CFG=ROOT/"configs/contour/priors.yaml"


def inputs():
    cfg=yaml.safe_load(CFG.read_text("utf-8-sig"))
    assert cfg==dict(dataset="neu",split="train",initializations=list(SEEDS),views=list(at.METHODS),device="cpu",
             noise_seed=20261224,noise_sd=.1,noise_clip=.25,perturbations=6,hidden_trials=False,
             epochs=15,lr=.003,batch=256,optimizer="AdamW",checkpoint="last",test_access=False)
    return signed([Path(__file__),Path(p.__file__),Path(part.__file__),part.FOLDS,part.INDEX,CFG,DATA,DOC,REF,
        Path(at.__file__),Path(budget.__file__),*[ROOT/"models/contour"/f for f in
        ("axis.py","features.py","evidence.py","readout.py","forest.py","tabular.py")]])


def annotations(names,reverse=False):
    result=[]
    for name in names:
        z=part.read_boxes(name)
        if reverse: z[:,1]=1.-z[:,1]
        xy=z[:,1:3]*HW[::-1]+WINDOW[:2]
        wh=z[:,3:]*HW[::-1]
        truth=np.column_stack((xy-wh*.5,xy+wh*.5)).astype(np.float32)
        a=z*[1,*SIZE[::-1],*SIZE[::-1]]
        result.append(dict(name=name,source=p.source_id("gc10",name),size=list(SIZE),shape=list(SHAPE),
                           truth=truth.tolist(),targets=a.tolist()))
    return result


def examples():
    t=part.table(True)
    raw=part.training_pixels()
    labels=annotations(list(t))
    rng=np.random.default_rng(20261224)
    parts=[]
    for j in range(0,len(labels),32):
        targets=[]; images=[]
        for y in labels[j:j+32]:
            bgr=cv2.cvtColor(raw[t[y["name"]]["index"]],cv2.COLOR_GRAY2BGR)
            mono=cv2.resize(bgr,(200,200),interpolation=cv2.INTER_LINEAR)[:,:,0]
            for b in y["truth"]:
                targets.append(b)
                images.append(mono)
        if not targets: continue
        ref=np.asarray(targets,dtype=np.float32)[:,None]
        noise=rng.normal(scale=.10,size=(len(ref),6,4)).clip(-.25,.25).astype(np.float32)
        box=ref+noise*wh4(ref)
        size=wh4(box)
        flip=size[...,0]>size[...,1]
        win=np.broadcast_to(np.asarray(WINDOW,np.float32),(len(ref),4))
        profile,_=profiles(dict(image=np.stack(images),window=win),dict(box=box,flip=flip))
        parts.append(dict(ref=np.broadcast_to(ref,box.shape),box=box,flip=flip,p=profile))
    data={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    assert data["box"].shape==(2848,6,4)
    return {k:v.reshape(-1,*v.shape[2:]) for k,v in data.items()}


def data_for(x,kind):
    box,ref,flip=x["box"],x["ref"],x["flip"]
    win=np.broadcast_to(np.asarray(WINDOW,np.float32),box.shape)
    ground=take_axis((ref-box)*SIGN/wh4(box),flip)
    return at.inputs(x["p"],box,win,flip,kind)+(torch.from_numpy(ground.clip(-.35,.35)),)


def file(seed,kind):
    assert seed in SEEDS and kind in at.METHODS
    return BANK/f"{kind}_s{seed}"/"last.npz"


def load(seed,kind):
    f=file(seed,kind)
    meta=read_json(f.parent/"receipt.json")
    assert meta["lock"]==digest(LOCK) and meta["seed"]==seed and meta["kind"]==kind
    assert meta["epoch"]==len(meta["loss"])==15 and meta["count"]==17088 and np.isfinite(meta["loss"]).all()
    assert meta["sha256"]==digest(f)
    model=readout.load_axis(f).eval()
    assert all(t.isfinite().all() for t in model.state_dict().values())
    assert meta["budget"]==budget.validate(budget.extra(model),p.DETECTOR,p.REFERENCE)
    return model,meta


def fit(x,seed,kind):
    f=file(seed,kind)
    if (f.parent/"receipt.json").exists(): return load(seed,kind)
    f.parent.mkdir(parents=True,exist_ok=False)
    start=timestamp(); clock=time.perf_counter()
    data=data_for(x,kind)
    assert len(data[0])==17088
    with patch.object(at,"SEED",seed): model,loss=at.fit(data)
    with f.open("xb") as dst: np.savez(dst,**{k:t.detach().numpy() for k,t in model.state_dict().items()})
    cost=budget.validate(budget.extra(model),p.DETECTOR,p.REFERENCE)
    put(f.parent/"receipt.json",dict(lock=digest(LOCK),seed=seed,kind=kind,epoch=15,count=len(data[0]),loss=loss,
        sha256=digest(f),started=start,finished=timestamp(),budget=cost,seconds=time.perf_counter()-clock))
    restored,r=load(seed,kind)
    with torch.inference_mode():
        z=[v[:128] for v in data[:3]]
        torch.testing.assert_close(model(*z),restored(*z),atol=0,rtol=0)
    print(timestamp(),kind,seed,loss[-1],r["seconds"],r["sha256"],flush=True)


def verify():
    assert read_json(LOCK)["files"]==inputs()
    models={}
    for kind in at.METHODS:
        for s in SEEDS:
            m,r=load(s,kind)
            models[f"{kind}_s{s}"]=dict(sha256=r["sha256"],receipt=digest(file(s,kind).parent/"receipt.json"),
                                       seconds=r["seconds"])
    assert len(set(v["sha256"] for v in models.values()))==9
    put(OUT/"priors.json",dict(models=models,lock=digest(LOCK)))
    print("verified",digest(OUT/"priors.json"),flush=True)


if __name__=="__main__":
    at.ready()
    action=sys.argv[1]
    if action=="lock":
        assert not LOCK.exists() and not BANK.exists()
        part.table(True)
        put(LOCK,dict(files=inputs(),created=timestamp(),series=at.METHODS,seeds=SEEDS,count=17088,window=WINDOW))
        print(digest(LOCK),flush=True)
    elif action=="fit":
        assert read_json(LOCK)["files"]==inputs()
        x=examples()
        for kind in at.METHODS:
            for s in SEEDS: fit(x,s,kind)
        verify()
    elif action=="verify": verify()
    else: raise SystemExit("lock, fit, verify")
