"""Linear algebra for sensitivity-weighted low-rank convolution, no layer fusion or detection resize.

The output of one dense 3x3 is approximated by a smaller 3x3 followed immediately by a
linear 1x1. The original BN, activation, residual paths and all pyramid interfaces stay in place.
"""
from copy import deepcopy
from dataclasses import dataclass
from math import prod

import numpy as np
import torch
from torch import nn
from ultralytics.nn.modules import Conv
from scipy.optimize import Bounds, LinearConstraint, milp


def eligible(model):
    layers={}
    for k,block in model.named_modules():
        if type(block)!=Conv or not hasattr(block,"bn"):
            continue
        op=block.conv
        if type(op)!=nn.Conv2d or not (op.kernel_size==(3,3) and op.groups==1 and op.weight.numel()>=8192):
            continue
        assert op.bias is None and op.padding==(1,1) and op.dilation==(1,1) and op.padding_mode=="zeros"
        assert op.out_channels%8==op.in_channels%8==0
        layers[k]=block
    assert len(layers)==27,len(layers)
    return layers


def scalars(block):
    bn=block.bn
    return bn.running_mean.detach().double().cpu(),(bn.running_var.detach().double().cpu()+bn.eps).sqrt()


def change(block,hw,r):
    c,h=block.conv.in_channels,block.conv.out_channels
    assert r<=h
    if r==h:
        return 0,0
    params=9*c*h-r*(9*c+h)
    return int(params),int(2*params*prod(hw))


@dataclass
class Solution:
    eigenvalues:torch.Tensor
    read:torch.Tensor
    write:torch.Tensor
    gram:torch.Tensor
    metric:torch.Tensor
    cov:torch.Tensor

    def atoms(self,k):
        c=self.gram.shape[0]
        assert 0<k<=c
        return self.read[:k,:],self.write[:,:k]

    def remaining(self,k):
        return float(self.eigenvalues[k:].sum()/self.eigenvalues.sum())


def solve(block,observed,condition=True):
    """Minimize a channel-metric projection error of the BN-normalized convolution.

    Z=diag(sigma)^(-1)(Y-mu), C=E[ZZ^T].
    H measures the local effect of standardized perturbations, plus an isotropic term.
    The top eigenspace of H^(1/2) C H^(1/2) gives the optimal rank-r approximation.
    """
    m,s=scalars(block)
    cov=observed["cov"].double()
    fisher=observed["gram"].double()
    c=len(s)
    assert cov.shape==fisher.shape==(c,c) and torch.isfinite(cov).all() and torch.isfinite(fisher).all()
    assert torch.trace(cov)>0 and torch.trace(fisher)>=0
    h=torch.eye(c,dtype=torch.float64)/c
    if condition and fisher.trace()>0:
        h=h+fisher/fisher.trace()
    value,basis=torch.linalg.eigh(h)
    assert value.min()>0
    root=(basis*value.sqrt())@basis.T
    inverse=(basis/value.sqrt())@basis.T
    vals,u=torch.linalg.eigh(root@cov@root)
    assert vals.min()>=-1e-9*vals.max()
    vals=vals.flip(0).clamp_min(0)
    u=u.flip(1)
    # Fix eigenvector sign to make the represented factors reproducible across sign conventions.
    u=u*u[u.abs().argmax(0),torch.arange(c)].sign()
    read=(u.T@root)/s[None,:]
    write=s[:,None]*(inverse@u)
    torch.testing.assert_close(write@read,torch.eye(c,dtype=h.dtype),atol=1.e-9,rtol=1.e-9)
    return Solution(vals,read,write,fisher,h,cov)


def allocation(layers,sizes,solutions,baseline,extra=51200):
    """One discrete constrained problem using only calibration spectra and operator costs.

    The full-width option keeps the original convolution. Per-layer errors are normalized by
    unprojected energy so a layer with large scale cannot dominate by units alone.
    """
    keys=list(layers)
    choices=[]
    for name,b in layers.items():
        for r in range(8,b.conv.out_channels+1,8):
            p,f=change(b,sizes[name],r)
            if p>0 or r==b.conv.out_channels:
                choices.append((name,r,p,f,solutions[name].remaining(r)))
    required=np.array([baseline[0]*.25,baseline[1]*.25+extra])
    saved=np.array([[p,g] for k,r,p,g,e in choices]).T
    costs=np.array([e for k,r,p,g,e in choices])
    unit=np.array([[k==z for k,r,*_ in choices] for z in keys],dtype=float)
    # Fixed tolerances and a single HiGHS thread. No use of validation measurements.
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected")
        result=milp(costs,integrality=np.ones(len(costs)),bounds=Bounds(0.,1.),
                    constraints=[LinearConstraint(unit,1.,1.),LinearConstraint(saved/required[:,None],1.,np.inf)],
                    options=dict(threads=1,mip_rel_gap=1.e-6,time_limit=60))
    assert result.success and result.mip_gap<2.e-6,result.message
    rank={k:r for (k,r,*_),a in zip(choices,result.x) if a>.5}
    assert len(rank)==len(keys) and (saved@np.rint(result.x)>=required).all()
    return rank


@torch.no_grad()
def factor(block,op,r):
    read,write=op.atoms(r)
    source=block.conv
    dev=source.weight.device
    wt=source.weight.detach().double().cpu().flatten(1)
    mu,_=scalars(block)
    first=read@wt
    # This diagonal rescaling cancels exactly and balances the two factors.
    balance=(write.norm(dim=0)/first.norm(dim=1).clamp_min(1.e-12)).sqrt()
    a=first*balance[:,None]
    b=write/balance[None,:]
    torch.testing.assert_close(b@a,write@read@wt,atol=1.e-9,rtol=1.e-8)
    down=nn.Conv2d(source.in_channels,r,3,stride=source.stride,padding=1,bias=False)
    point=Conv(r,source.out_channels,1,1,act=deepcopy(block.act))
    down.weight.copy_(a.reshape_as(down.weight))
    point.conv.weight.copy_(b[:,:,None,None])
    point.bn=deepcopy(block.bn).cpu()
    point.bn.running_mean.copy_(write@(read@mu))
    return nn.Sequential(down,point).to(device=dev,dtype=source.weight.dtype)


@torch.no_grad()
def apply(model,solutions,ranks):
    """Return a detached deployment copy, leaving the input network intact."""
    layers=eligible(model)
    assert ranks.keys()==layers.keys()==solutions.keys()
    out=deepcopy(model)
    for k,block in layers.items():
        r=ranks[k]
        if r==block.conv.out_channels:
            continue
        replacement=factor(block,solutions[k],r)
        for f in ("i","f","type"):
            if hasattr(block,f):
                setattr(replacement,f,getattr(block,f))
        replacement.np=sum(p.numel() for p in replacement.parameters())
        parent,name=k.rsplit(".",1)
        setattr(out.get_submodule(parent),name,replacement)
    out.train(model.training)
    return out


@torch.no_grad()
def dense_equivalent(model,solutions,ranks):
    """A separate implementation of the same projected linear kernels using the original dense graph."""
    out=deepcopy(model)
    for k,block in eligible(out).items():
        if ranks[k]==block.conv.out_channels:
            continue
        read,write=solutions[k].atoms(ranks[k])
        project=write@read
        weight=block.conv.weight
        weight.copy_((project@weight.double().cpu().flatten(1)).reshape(weight.shape))
        mu,_=scalars(block)
        block.bn.running_mean.copy_(project@mu)
    return out
