"""Audit decoder arithmetic with explicit counting conventions, independent of wall time."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from collections import Counter

class Count(TorchDispatchMode):
    cost=dict(abs=1,add=1,sub=1,rsub=1,mul=1,div=1,true_divide=1,reciprocal=1,neg=1,pow=1,clamp=2,
              clamp_min=1,clamp_max=1,relu=1,gt=1,lt=1,ge=1,le=1,eq=1,ne=1,maximum=1,minimum=1,
              floor=1,ceil=1,round=1,sqrt=1,square=1,where=1,logit=5,sigmoid=4,log=1,exp=1,tanh=5,
              logical_and=1,logical_or=1,bitwise_and=1,bitwise_or=1,bitwise_not=1,sign=1,signbit=1,
              rsqrt=2,silu=5,gelu=8,__or=1,__and=1)
    views=set("empty empty_like empty_strided arange slice unsqueeze squeeze cat stack expand expand_as reshape view _unsafe_view new_empty zeros zeros_like ones_like select select_scatter slice_scatter detach alias transpose copy_ contiguous clone permute flip unbind split split_with_sizes as_strided _to_copy lift_fresh lift_fresh_copy repeat full full_like new_zeros new_ones index index_select gather constant_pad_nd".split())
    def __init__(self):
        super().__init__()
        self.values=Counter()
        self.other=Counter()
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        result=func(*args,**(kwargs or {}))
        key=func._schema.name.split("::")[-1]
        op=key.rstrip("_")
        if key in self.views or key in ("to","unflatten","scatter","flatten","expand_as","view_as"):pass
        elif op in self.cost:self.values[key]+=self.cost[op]*result.numel()
        elif op in ("sum","amax","amin","max","min","mean"):
            self.values[key]+=args[0].numel()
        elif op=="grid_sampler_2d" or op=="grid_sampler":
            self.values[key]+=32*result.numel()
        elif op=="topk":
            self.values[key]+=32*args[0].numel()
        elif op=="linear":self.values[key]+=(2*args[0].shape[-1]+1)*result.numel()
        elif op=="addmm":self.values[key]+=(2*args[1].shape[-1]+1)*result.numel()
        elif op in ("_softmax","softmax"):
            self.values[key]+=5*args[0].numel()
        elif op in ("mm","bmm","mv","matmul"):
            self.values[key]+=2*args[0].shape[-1]*result.numel()
        else:self.other[key]+=1
        return result

def estimate(layer,nc,base,student,extra=256):
    # 80^2 + 40^2 + 20^2 for square 640. Includes repeated softmax, all feature calculations.
    dim=8400
    y=torch.full((1,nc+4,dim),.5)
    y[:,:4]=torch.tensor([320.,320.,180.,40.]).view(1,4,1)
    z=dict(boxes=torch.zeros(1,64,dim),scores=torch.zeros(1,nc,dim))
    step=torch.full((1,dim,1),32.)
    mode=Count()
    with torch.inference_mode(),mode:
        out=layer(y,z,step)
    assert not mode.other,mode.other
    assert out.shape==y.shape and out.isfinite().all()
    params=sum(q.numel() for q in layer.state_dict().values())
    added=[params+extra,sum(mode.values.values())]
    total=[a+b for a,b in zip(student,added)]
    return dict(base=base,compact=student,layer_scalars=params,extra_constants=extra,
                decoder=added,operators=dict(mode.values),total=total,
                reduction=[100*(1-a/b) for a,b in zip(total,base)],locations=dim)
