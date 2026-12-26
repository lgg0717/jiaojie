"""Check the four archived model states, and equality of the actual deployment checkpoint to the primary readout."""
import argparse, json, math, statistics, csv, io
from pathlib import Path
import torch
import numpy as np
from scripts.exposure.gate import ROOT,RUNS,PASSES,digest,read_json,history,METRIC,identity,REPORT,LOCK
from models.exposure.average import READOUTS

def chosen(state,keys):
    return torch.stack([state[str(k)].reshape(-1)[0] for k in keys]).numpy()
def decode(path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    net=ck.get('ema')
    if net is None:net=ck['model']
    return net.state_dict()
def agree(checkpoint,weights):
    a=decode(checkpoint)
    assert set(a)==set(weights)
    for k,y in weights.items():
        target=y.half().nan_to_num().float() if y.is_floating_point() else y
        assert torch.equal(a[k].float(),target.float()),k
    return len(a)
def assess(p,i,scan):
    path=p/f'shadows/epoch{i:03}.pt'
    e=p/f'coverage/transfer{i:03}.npz'
    data=torch.load(path,weights_only=True,map_location='cpu')
    assert tuple(data)==READOUTS
    with np.load(e) as z:
        names=z['probe_names'];q=z['updates']
        t=np.stack([chosen(data[k],names) for k in READOUTS])
        assert np.array_equal(t,z['stats'])
        assert np.array_equal(t[0],z['readout'])
        assert np.isfinite(t).all()
        active=int((q[:,3]>0).sum())
        w=q[:,3] if active else q[:,4]
        ess=float(w.sum()**2/np.dot(w,w))
        r=dict(epoch=i,steps=len(q),active=active,effective=ess,largest=float(w.max()/w.sum()),
               cells=len(z["positions"]),mass=float(w.sum()),shadow=digest(path),observations=digest(e))
    if scan:
        for other in READOUTS[1:]:
            assert set(data['excess'])==set(data[other])
            ss=dd=0.
            for k,y in data['excess'].items():
                if not y.is_floating_point():continue
                a=y.double()
                b=data[other][k].double()
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                dd+=float((a-b).square().sum())
                ss+=float(a.square().sum())
            r[other+'_relative_l2']=math.sqrt(dd/ss)
    return r,data
def main(name,mode):
    torch.set_num_threads(1)
    assert name in PASSES and mode in ['preview','write','verify']
    p=RUNS/name
    rec=read_json(p/'record.json')
    assert rec['spec']['exposure_lock']==digest(LOCK)
    if mode=='preview':
        latest=len(history(p))
        r,_=assess(p,latest,True)
        print(name,{k:v for k,v in r.items() if k not in ('observations','shadow')})
        return
    a=read_json(p/'exposure_audit.json')
    assert rec['status']=='completed' and len(history(p))==60
    best=a['best_epoch']
    details=[];tests=[]
    for i in range(1,61):
        r,data=assess(p,i,True)
        for k,f in [('shadow',f'shadows/epoch{i:03}.pt'),('observations',f'coverage/transfer{i:03}.npz')]:
            assert a['files'][f'runs/{name}/{f}']==r[k]
        details.append(r)
        for role,e in [('best',best),('last',60)]:
            if i==e:
                x=p/f'weights/{role}.pt'
                assert digest(x)==rec[role+'_sha256']
                tests.append([i,role,agree(x,data['excess']),digest(x)])
        del data
    assert len(tests)==2
    out=dict(run=name,lock=digest(LOCK),audit=digest(p/'exposure_audit.json'),program=digest(Path(__file__)),
             verified=tests,profile=details)
    path=REPORT/'readouts'/f'{name}.json'
    path.parent.mkdir(exist_ok=True)
    if mode=='write':
        with path.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
    else:assert read_json(path)==out
    print(name,'signed snapshots 60 x 4, weights',tests[0][:3],tests[1][:3],mode)
if __name__=='__main__':
    import sys
    main(*sys.argv[1:])
