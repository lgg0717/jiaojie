"""Measure matched channel residuals on train, then deploy them on the reserved training images."""
from pathlib import Path
import time,argparse
from copy import deepcopy
import torch
import numpy as np
import cv2
from scripts.rankstep.gradients import ROOT,RUNS,put,read,digest,serial,now,init,DATA,SEEDS
from scripts.transverse.initialize import pretrained,state_hash
from scripts.continuity.parts import checked,mask_names,xywh2xyxy,sample_set,read_images
from scripts.subspace.diagnose import profile_model,BASE
from models.rim.contrast import (RANK,ALL,TYPES,segments,Accumulate,expand,basis,split)

OUT=ROOT/'reports/rim'
WORK=RUNS/'rim'
LOCK=OUT/'pilot_lock.json'
PATHS=('scripts/rim/__init__.py','models/rim/__init__.py','models/rim/contrast.py','scripts/rim/extract.py',
       'scripts/rim/confirm.py','reports/rim/训练图预设.md','scripts/continuity/parts.py','scripts/rankstep/gradients.py',
       'scripts/subspace/sample.py','scripts/transverse/initialize.py','models/section/filters.py','models/peer/network.py',
       'models/regression.py','scripts/edge_init.py','scripts/subspace/diagnose.py')


def environment():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(516)
    torch.use_deterministic_algorithms(True)


def inputs():
    docs=list(PATHS)
    for ds in DATA:
        docs+=[f"runs/continuity/{ds}.npz",f"runs/section/pilot/{ds}/record.json"]
        for s in SEEDS:
            docs.append(f"runs/{ds}_r0_s{s}/weights/best.pt")
            docs += [f"runs/transverse/initial/tv_{ds}_ordinary_s{s}/"+k for k in ("initial.pt","summary.json")]
    return {p:digest(ROOT/p) for p in docs}


def lock():
    assert not LOCK.exists()
    from scripts.rim.confirm import check_segments
    e=check_segments()
    put(LOCK,serial(dict(date=now(),files=inputs(),error=e,methods=ALL,rank=RANK)))
    print(now(),digest(LOCK),e,flush=True)


def model(ds,s):
    base,_,_,meta=init(ds,s)
    base.eval().requires_grad_(False)
    base.criterion=None
    ref,path=pretrained(ds,s,'r0',torch.device('cpu'))
    assert meta['parent_sha256']==digest(path)
    names=mask_names(ref)[1]
    assert len(names)==10
    return ref,base,names,meta


def readback(ds,part):
    with np.load(RUNS/'continuity'/f'{ds}.npz',allow_pickle=False) as z:
        ids,truth,ptr,cells=[z[k]for k in ('names','truths','index','cells')]
    assert len(part)==64 and all(part[int(x[0])][0].name==x[1] for x in ids)
    assert len(set(x[3] for x in ids))<=64
    return ids,truth,ptr,cells


@torch.no_grad()
def capture(ds,s):
    assert ds in DATA and s in SEEDS
    assert read(LOCK)['files']==inputs()
    if s!=42:assert read(OUT/'readout42.json')['proceed']
    folder=WORK/f'{ds}_{s}'
    folder.mkdir(exist_ok=False,parents=True)
    log=folder/'progress.log'
    def note(*args):
        with log.open('a',encoding='utf8') as h:
            print(now(),*args,file=h,flush=True)
    start=now()
    tick=time.perf_counter()
    ref,base,keys,meta=model(ds,s)
    _,held=checked(ds)
    fit,other=sample_set(ds)
    assert [x[0] for x in held]==[x[0] for x in other] and meta['fit']==[x[0].name for x in fit]
    assert not set(str(a[2]) for a in fit)&set(str(a[2])for a in held)
    ids,truth,ptr,cells=readback(ds,held)
    acc=Accumulate(ref,base,keys)
    anchors=[]
    ng=[]
    note('begin',ds,s)
    with torch.inference_mode():
        for t,piece in enumerate((fit,held)):
            count=0
            for j,(x,tg,flags) in enumerate(read_images(ds,piece,4)):
                acc.labels(tg,flags,bool(t))
                ref(x)
                assert acc.seen==set(keys)
                count+=int(flags.sum())
                if t:
                    for b,i in flags.nonzero().tolist():
                        anchors.append([str(b+4*j),str(i+1)])
                if (j+1)%8==0: note('cov',t,4*(j+1))
            ng.append(count)
    acc.close()
    assert anchors==[[q[0],q[2]] for q in ids if q[5]=='1']
    data={'keys':np.array(keys),'layers':np.array([acc.sizes[k] for k in keys]),'true_counts':np.array(ng)}
    solutions={m:{} for m in TYPES}
    bylayer=[]
    scalars=extra=adds=0
    for j,k in enumerate(keys):
        mat=acc.cov[k]
        lines=torch.cat(acc.marks[k])
        assert lines.shape[:3]==(ng[1],2,2)
        residue,sd=acc.weights[k]
        b,a=residue.shape[:2]
        scalars+=(9*a+b)*RANK
        extra+=2*(9*a+b)*RANK*acc.sizes[k]**2
        adds+=b*acc.sizes[k]**2
        data[f'M{j}']=mat.numpy()
        data[f'lines{j}']=lines.numpy()
        data[f'error{j}']=residue.numpy()
        data[f'sd{j}']=sd.numpy()
        for z,m in enumerate(TYPES):
            u=basis(mat[z])
            A,B=split(residue,sd,u)
            solutions[m][k]=(A,B)
            data[f'a_{m}_{j}']=A.numpy()
            data[f'b_{m}_{j}']=B.numpy()
            torch.testing.assert_close((B@A.flatten(1))/sd[:,None],u@(u.T@residue.flatten(1)),rtol=1.e-9,atol=1.e-12)
        bylayer.append([a,b,acc.sizes[k]])
    assert scalars==25600 and extra+adds==45619200,(bylayer,scalars,extra,adds)
    dest=folder/'factors.npz'
    np.savez_compressed(dest,**data)
    del ref,acc,data
    lift=time.perf_counter()-tick
    out=np.full((len(ALL),len(cells),5),np.nan,dtype=np.float32)
    states={}
    for l,variant in enumerate(ALL):
        net=base if not l else expand(deepcopy(base),solutions[variant]).eval().requires_grad_(False)
        p,ops=profile_model(net)
        assert p==meta['parameters']+bool(l)*scalars
        assert ops==meta['ops']+bool(l)*extra,(ops,meta['ops'],extra)
        ops+=51200+bool(l)*adds
        assert p*4<=BASE[ds][0]*3 and ops*4<=BASE[ds][1]*3
        states[variant]=dict(parameters=p,ops=ops,initial=state_hash(net))
        for z,(x,tg,flags) in enumerate(read_images(ds,held,4)):
            pred=net(x)[0]
            assert torch.isfinite(pred).all()
            for i,item in enumerate(ids):
                b=int(item[0])-4*z
                if not 0<=b<len(x):continue
                j=int(item[2])-1
                label=int(tg[b,j,0])
                assert int(item[5])==int(flags[b,j])
                np.testing.assert_allclose(xywh2xyxy(tg[b,j:j+1,1:])[0].numpy(),truth[i],atol=1.e-5)
                sl=slice(*ptr[i:i+2])
                loc=torch.as_tensor(cells[sl],dtype=torch.long)
                c=pred[b,:,loc].T
                out[l,sl,:4]=xywh2xyxy(c[:,:4]).numpy()
                out[l,sl,4]=c[:,4+label].numpy()
        assert state_hash(net)==states[variant]['initial'] and np.isfinite(out[l]).all()
        del net
        note('support',variant)
    assert states['off']['initial']==meta['initial_state_sha256']
    meas=folder/'locations.npz'
    np.savez_compressed(meas,prediction=out)
    info=dict(dataset=ds,seed=s,states=states,parent=meta['parent_sha256'],start=start,end=now(),seconds=time.perf_counter()-tick,
              calibration_and_hold_s=lift,files={k.name:digest(k) for k in (dest,meas)},observations=ng,lock=digest(LOCK))
    put(folder/'summary.json',serial(info))
    print(ds,s,ng,states['rim']['parameters'],states['rim']['ops'],now(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=('unit','lock','capture'))
    parser.add_argument("dataset",nargs="?",choices=DATA)
    parser.add_argument("seed",type=int,nargs="?",choices=SEEDS)
    q=parser.parse_args()
    environment()
    if q.action=='lock':lock()
    elif q.action=='capture':capture(q.dataset,q.seed)
    else:
        from scripts.rim.confirm import unit
        unit()
