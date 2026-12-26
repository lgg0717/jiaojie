"""Recover four output directions of the *lost* response at each compressed FPN convolution."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Conv

RANK=4
TYPES=("rim","ends","raw")
ALL=("off",)+TYPES


def segments(t,thin,m):
    """Return image indices and exact linear functionals on cell-constant tangent strips."""
    keep=(t[...,3:]>0).all(-1)&thin.bool()
    batch,j=keep.nonzero(as_tuple=True)
    q=t[batch,j,1:].double()*(m/640)
    loc,wh=q[:,:2],q[:,2:]
    short=wh.argmin(1)
    grid=torch.arange(m,dtype=q.dtype,device=t.device)
    ret=[]
    for axis in (short,1-short):
        a=axis[:,None]
        along=loc.gather(1,1-a)
        hw=wh.gather(1,1-a)*.5
        width=(torch.minimum(grid+1,along+hw)-torch.maximum(grid,along-hw)).clamp_min(0.)
        width=width/width.sum(1,keepdim=True).clamp_min(1.e-14)
        both=[]
        for sign in (-1.,1.):
            edge=loc.gather(1,a)+.5*sign*wh.gather(1,a)
            def hat(offset):
                k=(edge+offset*sign-.5).clamp(0,m-1)
                return (1.-(grid-k).abs()).clamp_min(0)
            dif=hat(-.5)-hat(.5)
            z=width.unsqueeze(2)*dif.unsqueeze(1)
            both.append(torch.where(a.unsqueeze(2)==0,z,z.transpose(1,2)))
        ret.append(torch.stack(both,1).flatten(2))
    return batch,j,torch.stack(ret,1)


def remainder(full,pair):
    d,point=pair
    a,b=d.in_channels,point.conv.out_channels
    assert d.groups==a and d.out_channels==4*a and d.kernel_size==(3,3)
    assert d.stride==full.conv.stride and full.conv.padding==(1,1)
    D=d.weight.detach().double().view(a,4,9)
    P=point.conv.weight.detach().double().view(b,a,4)
    source=full.conv.weight.detach().double().view(b,a,9)
    R=source-torch.einsum('oik,ikp->oip',P,D)
    sd=(full.bn.running_var.detach().double()+full.bn.eps).sqrt()
    assert torch.all(sd>0)
    return (R/sd[:,None,None]).view(b,a,3,3),sd


def basis(c):
    assert c.ndim==2 and c.shape[0]==c.shape[1] and c.dtype==torch.float64
    vals,V=torch.linalg.eigh((c+c.T)*.5)
    assert vals[-RANK]>1.e-12
    U=V[:,-RANK:]
    torch.testing.assert_close(U.T@U,torch.eye(RANK,dtype=c.dtype,device=c.device))
    return U.contiguous()


def split(residue,sd,u):
    """The product is diag(sd) U U' R. Balance the spatial and point factors."""
    b,a=residue.shape[:2]
    assert u.shape==(b,RANK)
    read=u.T@residue.flatten(1)
    mix=sd[:,None]*u
    alpha=(mix.norm(dim=0)/read.norm(dim=1).clamp_min(1.e-18)).sqrt()
    return (read*alpha[:,None]).view(RANK,a,3,3),mix/alpha[None,:]


class Joint(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.local=deepcopy(original)
        self.shared=nn.Conv2d(original.in_channels,RANK,3,stride=original.stride,padding=1,bias=False)

    def forward(self,x):
        return torch.cat((self.local(x),self.shared(x)),dim=1)


@torch.no_grad()
def add(pair,A,B):
    d,old=pair
    joint=Joint(d)
    b=old.conv.out_channels
    point=Conv(d.out_channels+RANK,b,1,1,act=deepcopy(old.act))
    joint.shared.weight.copy_(A)
    point.conv.weight.copy_(torch.cat((old.conv.weight,B[:,:,None,None].to(old.conv.weight)),1))
    point.bn=deepcopy(old.bn)
    out=nn.Sequential(joint,point)
    for prop in ("i","f","type"):
        if hasattr(pair,prop):setattr(out,prop,getattr(pair,prop))
    out.np=sum(x.numel() for x in out.parameters())
    return out


@torch.no_grad()
def expand(net,solutions):
    assert len(solutions)==10
    for k,(A,B) in solutions.items():
        assert 13<=int(k.split('.')[1])<=22
        parent,attr=k.rsplit(".",1)
        piece=add(net.get_submodule(k),A,B)
        setattr(net.get_submodule(parent),attr,piece)
    net.yaml["steel_architecture"]="rim"
    net.yaml["joint_outputs"]=list(solutions)
    return net


class Accumulate:
    def __init__(self,full,compressed,keys):
        self.keys=tuple(keys)
        assert len(self.keys)==10
        self.weights={k:remainder(full.get_submodule(k),compressed.get_submodule(k)) for k in self.keys}
        self.cov={k:torch.zeros((3,len(R),len(R)),dtype=torch.double) for k,(R,sd) in self.weights.items()}
        self.marks={k:[] for k in self.keys}
        self.hooks=[full.get_submodule(k).conv.register_forward_pre_hook(self.hook(k)) for k in self.keys]
        self.sizes={}
        self.seen=set()

    def labels(self,t,thin,held):
        assert not self.seen or self.seen==set(self.keys)
        self.seen.clear()
        self.held=held
        self.masks={m:segments(t,thin,m) for m in (20,40)}

    def hook(self,k):
        def observe(layer,inputs):
            assert k not in self.seen
            self.seen.add(k)
            R,sd=self.weights[k]
            e=F.conv2d(inputs[0],R.float(),stride=layer.stride,padding=1)
            b,c,m,n=e.shape
            assert n==m
            self.sizes[k]=m
            idx,j,filters=self.masks[m]
            if len(idx):
                lines=(filters.flatten(1,2)@e[idx].flatten(2).transpose(1,2).double()).reshape(-1,2,2,c)
            else:
                lines=torch.empty(0,2,2,c,dtype=torch.double)
            if self.held:
                self.marks[k].append(lines)
            else:
                for d in range(2):
                    a=lines[:,d].flatten(0,1)
                    self.cov[k][d].add_(a.T@a)
                raw=e.permute(0,2,3,1).reshape(-1,c).double()
                self.cov[k][2].add_(raw.T@raw)
        return observe

    def close(self):
        for h in self.hooks:h.remove()
        self.hooks=[]
