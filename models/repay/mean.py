"""Uniform mean of this epoch's post-update floating-point state. No sampling weights."""
import numpy as np
import torch
from models.exposure.average import state

class EpochMean:
    def __init__(self):
        self.ema=None
        self.steps=0
        self.active=False
    @torch.no_grad()
    def start(self,model,shadow):
        assert not self.active
        if self.ema is not None:
            shadow.load_state_dict(self.ema,strict=True)
            self.ema=None
        q=state(model)
        self.keys=tuple(q)
        assert all(x.dtype==torch.float32 for x in q.values()) and self.keys==tuple(state(shadow))
        self.monitor=tuple(k for k,x in q.items() if x.numel() and k.endswith(('weight','bias','running_mean','running_var')))
        self.series=[]
        self.mean=None
        self.active=True
    @torch.no_grad()
    def after(self,model):
        assert self.active
        self.steps+=1
        q=state(model)
        assert tuple(q)==self.keys
        self.series.append(torch.stack([q[k].reshape(-1)[0] for k in self.monitor]))
        vals=list(q.values())
        if self.mean is None:self.mean=[x.clone() for x in vals]
        else:torch._foreach_lerp_(self.mean,vals,1./len(self.series))
    @torch.no_grad()
    def finish(self,shadow):
        assert self.active and len(self.series)
        self.active=False
        self.ema={k:x.clone()for k,x in shadow.state_dict().items()}
        shadow.load_state_dict({**self.ema,**dict(zip(self.keys,self.mean,strict=True))},strict=True)
        self.mean=None
        z=shadow.state_dict()
        m=torch.stack([z[k].reshape(-1)[0] for k in self.monitor])
        return dict(step_states=torch.stack(self.series).cpu().numpy(),state_keys=np.array(self.monitor),
                    epoch_mean=m.cpu().numpy(),cumulative_steps=self.steps)

def check_mean(data):
    u=data['step_states'].astype(float); r=data['epoch_mean'].astype(float)
    assert u.ndim==2 and u.shape[0]>=1 and u.shape[1]==len(data['state_keys'])==len(r)
    assert np.isfinite(u).all() and np.isfinite(r).all()
    rel=np.abs(r-u.mean(0))/np.maximum(1,np.abs(u).max(0))
    assert rel.max()<2.e-6,rel.max()
    return dict(mean_steps=len(u),mean_count=u.size,mean_error=float(rel.max()))

def unit(device):
    # Exercise non-floating buffers, restore the optimizer's EMA and check every parameter.
    from copy import deepcopy
    net=torch.nn.Sequential(torch.nn.Conv2d(3,5,3),torch.nn.BatchNorm2d(5)).to(device)
    ref=deepcopy(net);q=EpochMean()
    with torch.no_grad():
        for length in (1,19,54):
            q.start(net,ref)
            if length>1:assert all(torch.equal(ref.state_dict()[k],x)for k,x in ema.items())
            snaps=[]
            for i in range(length):
                for v in state(net).values():v.add_(torch.randn_like(v)*.05)
                ref[1].num_batches_tracked.add_(1)
                snaps.append({k:x.clone()for k,x in state(net).items()})
                q.after(net)
            ema={k:v.clone() for k,v in ref.state_dict().items()}
            out=q.finish(ref)
            assert check_mean(out)['mean_steps']==length
            for k,x in ref.state_dict().items():
                if k in snaps[0]:
                    y=torch.stack([w[k].double() for w in snaps]).mean(0)
                    torch.testing.assert_close(x.double(),y,atol=2.e-6,rtol=2.e-6)
                else:assert torch.equal(x,ema[k])
