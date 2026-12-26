"""Integrate SGD states over the extra short-side IoU cost carried by TAL positives.

This collector never supplies a gradient or an extra prediction. The online detector
and the stock exponential shadow both follow their own unmodified update equations.
"""
import numpy as np
import torch
from pathlib import Path

READOUTS=("excess","flat","length","native")
FIELDS=("batch","item","cell","width","height","quality")
TRACE=("update","first","last","excess","flat","length","quality","thin")
def state(net):
    return {k:v.detach() for k,v in net.state_dict().items() if torch.is_floating_point(v)}
def energy(grid):
    w,h,q=grid[:,3:].double().unbind(1)
    u,v=torch.minimum(w,h),torch.maximum(w,h)
    slim=q*(v>=4*u)
    j=slim/(1+v)
    return torch.stack(((slim/(1+u)-j).sum(),j.sum(),q.sum(),slim.sum()))

class Integrator:
    def __init__(self):
        self.original=None
        self.global_step=0
        self.seen=0
        self.boundary=0
        self.carry=None
        self.open=False
        self.hook=None

    @torch.no_grad()
    def start(self,model,ema,loss):
        assert not self.open
        self.open=True
        if self.original is not None:
            ema.load_state_dict(self.original,strict=True)
            self.original=None
        s=state(model)
        self.keys=tuple(s)
        assert self.keys==tuple(state(ema)) and all(v.dtype==torch.float32 for v in s.values())
        self.arrays=[None,None,None]
        self.mass=np.zeros(3,dtype=np.float64)
        self.rows=[]
        self.events=[]
        self.samples=[]
        self.batches=0
        self.current=None
        self.probe=tuple(k for k,v in s.items() if v.numel() and k.endswith(('weight','bias','running_mean','running_var')))
        self.hook=loss.register_forward_pre_hook(self.record)

    def before(self):
        assert self.open
        self.batches+=1
        self.seen+=1

    @torch.no_grad()
    def record(self,module,args):
        _,_,_,target,scores,_,mask,_,_=args
        items,cell=mask.nonzero(as_tuple=True)
        dim=target[items,cell,2:].float()-target[items,cell,:2].float()
        q=scores[items,cell].float().amax(1)
        r=torch.stack([torch.full_like(q,self.batches-1),items.float(),cell.float(),*dim.unbind(1),q],1)
        self.rows.append(r)
        m=energy(r)
        self.current=m if self.current is None else m+self.current

    @torch.no_grad()
    def step(self,model):
        assert self.open and self.seen>self.boundary
        m=self.current
        if self.carry is not None:m=self.carry if m is None else self.carry+m
        g,l,total,thin=([0.]*4 if m is None else m.tolist())
        assert np.isfinite([g,l,total,thin]).all() and min(g,l,total,thin)>=0
        self.carry=None
        self.current=None
        self.global_step+=1
        self.events.append([self.global_step,self.boundary,self.seen-1,g,1.,l,total,thin])
        self.boundary=self.seen
        raw=state(model)
        assert tuple(raw)==self.keys
        vals=list(raw.values())
        self.samples.append(torch.stack([raw[k].reshape(-1)[0] for k in self.probe]))
        for j,w in enumerate((g,1.,l)):
            if w==0:continue
            self.mass[j]+=w
            if self.arrays[j] is None:
                self.arrays[j]=[x.clone() for x in vals]
            else:
                torch._foreach_lerp_(self.arrays[j],vals,float(w/self.mass[j]))

    @torch.no_grad()
    def end(self,ema,save_to=None):
        assert self.open and len(self.events)
        self.open=False
        self.hook.remove()
        self.hook=None
        self.carry=self.current
        self.current=None
        self.original={k:v.clone() for k,v in ema.state_dict().items()}
        snapshots={}
        for j,n in enumerate(READOUTS):
            if j==3:
                s=self.original
            else:
                a=self.arrays[j] if self.arrays[j] is not None else self.arrays[1]
                s={**self.original,**dict(zip(self.keys,a,strict=True))}
            snapshots[n]=s
        ema.load_state_dict(snapshots['excess'],strict=True)
        def probe(s):
            return torch.stack([s[k].reshape(-1)[0] for k in self.probe]).cpu().numpy()
        if save_to is not None:
            f=Path(save_to)
            f.parent.mkdir(exist_ok=True,parents=True)
            with f.open('xb') as h:
                torch.save({n:{k:v.cpu() for k,v in s.items()} for n,s in snapshots.items()},h)
        out=dict(positions=torch.cat(self.rows).cpu().numpy() if self.rows else np.empty((0,len(FIELDS)),np.float32),
                 position_names=np.array(FIELDS),updates=np.array(self.events),update_names=np.array(TRACE),
                 probes=torch.stack(self.samples).cpu().numpy(),probe_names=np.array(self.probe),
                 stats=np.stack([probe(snapshots[k]) for k in READOUTS]),stat_names=np.array(READOUTS),
                 readout=probe(ema.state_dict()),seen=self.seen,
                 remainder=np.zeros(4) if self.carry is None else self.carry.cpu().numpy())
        self.arrays=self.rows=self.samples=None
        return out
