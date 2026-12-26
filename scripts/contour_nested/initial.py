"""Initialize each outer student from its training-only final teacher and 192 inner training images."""
from scripts.contour_nested import layout as L
from scripts.contour_nested.layout import (ROOT,RUNS,OUT,PRE,NC,Path,DATA,COST,sys,np,put,signed,read_json,
                                            digest,torch,timestamp)
from scripts.transverse.initialize import (load_checkpoint,state_hash,full_moments,convert,setup,new_model,
                                           verify_model,profile_model,read_images)
from scripts.subspace.sample import cv2
from models.regression import SpanProjection
from models.repay.mean import unit
import time

LOCK=OUT/"initial_lock.json"
DIR=RUNS/"contour_nested_initial"


def inputs():
    return signed([Path(__file__),Path(L.__file__),L.DOC,L.MEM,PRE,*[ROOT/k for k in (
         "scripts/transverse/initialize.py","scripts/subspace/diagnose.py","scripts/guided_train.py",
         "scripts/subspace/sample.py","scripts/section/sampling.py","scripts/retention/observe.py",
         "scripts/peer/prepare.py","scripts/edge_init.py","models/steel.py","models/peer/network.py",
         "models/section/filters.py","models/repay/mean.py","models/exposure/average.py","models/regression.py")]])


def path(ds,k):
    assert ds in DATA and k in range(3)
    return DIR/f"{ds}_hold{k}"


def reference(ds,k,device):
    file=L.source(ds,k)
    net,ckpt=load_checkpoint(file,device=device,fuse=False)
    assert ckpt["training_only"] and ckpt["epoch"]==99 and ckpt["train_args"]["seed"]==912+k
    assert not ckpt["train_args"]["val"] and ckpt["train_args"]["name"]==L.teacher(ds,k).name
    assert net.yaml["steel_architecture"]=="r0" and net.model[-1].nc==NC[ds]
    assert getattr(net.model[-1].dfl,"mode","base")=="base"
    return net.float().eval().requires_grad_(False)


def check(ds,k):
    f=path(ds,k)
    a=read_json(f/"summary.json")
    assert a["lock"]==digest(LOCK) and a["dataset"]==ds and a["fold"]==k
    assert digest(f/"initial.pt")==a["weights"] and digest(f/"moments.npz")==a["moments"]
    assert read_json(L.MEM)["splits"][ds][k]["fit"]==a["fit"] and len(set(a["fit"]))==192
    assert a["parent"]==digest(L.source(ds,k)) and tuple(a["cost"])==COST[ds]
    return a


def restore(ds,k):
    info=check(ds,k)
    m=new_model(NC[ds],True)
    m.load_state_dict(torch.load(path(ds,k)/"initial.pt",map_location="cpu",weights_only=True),strict=True)
    assert verify_model(m,NC[ds],True)==COST[ds][0] and state_hash(m)==info["initial_state"]
    return m,info


def prepare(ds,k):
    assert read_json(LOCK)["files"]==inputs()
    f=path(ds,k)
    if (f/"summary.json").exists(): return restore(ds,k)[1]
    start=time.perf_counter()
    stamp=timestamp()
    parent=reference(ds,k,"cpu")
    orig=state_hash(parent)
    names=L.fit_names(ds,k)
    assert names==read_json(L.MEM)["splits"][ds][k]["fit"]
    part=[(ROOT/f"data/{ds}/images/train"/n,None,None) for n in names]
    # full_moments consumes images only. The tuple placeholders carry no scoring information.
    values=full_moments(parent,ds,part)
    assert len(values)==27 and state_hash(parent)==orig
    m,dense=convert(parent,values)
    test=new_model(NC[ds],True)
    test.load_state_dict(m.state_dict(),strict=True)
    assert state_hash(test)==state_hash(m)
    assert verify_model(m,NC[ds],True)==COST[ds][0]
    n,ops=profile_model(test)
    assert (n,ops+51200)==COST[ds]
    x=next(read_images(ds,part,2))[0]
    with torch.inference_mode():
        small=m.eval()(x)[0];full=dense.eval()(x)[0]
        torch.testing.assert_close(small,test.eval()(x)[0],rtol=0,atol=0)
        gap=float((small-full).abs().max())
        assert gap<.08 and small.isfinite().all(),gap
        head=test.model[-1]
        head.dfl=SpanProjection(head.dfl,"span")
        assert test(x)[0].isfinite().all() and state_hash(test)==state_hash(m)
    state={k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()}
    f.mkdir(parents=True,exist_ok=False)
    with (f/"initial.pt").open("xb") as dst: torch.save(state,dst)
    with (f/"moments.npz").open("xb") as dst: np.savez_compressed(dst,**{key:a["full"].numpy() for key,a in values.items()})
    put(f/"summary.json",dict(lock=digest(LOCK),dataset=ds,fold=k,parent=digest(L.source(ds,k)),
        teacher_state=orig,initial_state=state_hash(m),fit=names,layers=27,cost=COST[ds],gap=gap,
        weights=digest(f/"initial.pt"),moments=digest(f/"moments.npz"),started=stamp,finished=timestamp(),
        seconds=time.perf_counter()-start))
    model,a=restore(ds,k)
    assert all(torch.equal(v,model.state_dict()[key]) for key,v in state.items())
    print(timestamp(),ds,k,gap,a["initial_state"],flush=True)
    return a


def verify():
    assert read_json(LOCK)["files"]==inputs()
    items={}
    for ds in DATA:
        for k in range(3):
            r=check(ds,k)
            f=path(ds,k)
            items[f"{ds}_{k}"]=dict(file=digest(f/"summary.json"),initial=r["initial_state"],parent=r["parent"])
    assert len(set(x["initial"] for x in items.values()))==6
    put(OUT/"initial.json",dict(lock=digest(LOCK),items=items))
    print(digest(OUT/"initial.json"),flush=True)


if __name__=="__main__":
    assert __debug__ and Path.cwd()==ROOT and sys.dont_write_bytecode
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if sys.argv[1:]==["lock"]:
        assert not DIR.exists() and not LOCK.exists()
        L.verify()
        unit("cpu")
        put(LOCK,dict(files=inputs(),created=timestamp(),teacher_epoch=100,inner_fit=192,compression="depthwise",
                      train_only=True,tensor_mean_unit=True))
        print(digest(LOCK),flush=True)
    elif sys.argv[1:]==["prepare"]:
        setup()
        L.verify()
        for ds in DATA:
            for k in range(3): prepare(ds,k)
        verify()
    elif sys.argv[1:]==["verify"]: verify()
    else: raise SystemExit("lock, prepare or verify")
