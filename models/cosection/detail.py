"""A fixed pair of signed detail channels per input, injected at two existing decimators."""
from torch import nn
import torch

KINDS=("shared","mean","larger")
LEVELS=(17,20)
EXTRA_PARAMETERS=2*(64*64+128*128)
# Reserve 32 arithmetic/comparison operations per input plane per output block.
EXTRA_COST=32*(64*40*40+128*20*20)
POINTWISE=4*(64**2*40*40+128**2*20*20)


def pair(p,q,kind):
    if kind=="mean":return .5*(p+q)
    lo=torch.minimum(p,q)
    hi=torch.maximum(p,q)
    common=lo.clamp_min(0)+hi.clamp_max(0)
    if kind=="larger":
        return torch.where(common==0,torch.zeros_like(common),p+q-common)
    if kind!="shared":raise ValueError(kind)
    return common


def detail(x,kind):
    a=x[:,:,0::2,0::2]
    b=x[:,:,0::2,1::2]
    c=x[:,:,1::2,0::2]
    d=x[:,:,1::2,1::2]
    return torch.cat((pair(b-a,d-c,kind),pair(c-a,d-b,kind)),1)


class Local(nn.Module):
    def __init__(self,depth,kind):
        super().__init__()
        assert kind in KINDS and isinstance(depth,nn.Conv2d)
        self.depth=depth
        self.kind=kind

    def forward(self,x):
        y=self.depth(x)
        return torch.cat((y,detail(x,self.kind).to(y.dtype)),1)


@torch.no_grad()
def attach(net,kind):
    assert kind in KINDS and net.yaml["steel_architecture"]=="section"
    count=sum(p.numel()for p in net.parameters())
    for j,n in zip(LEVELS,(64,128)):
        m=net.model[j]
        depth,block=m
        conv=block.conv
        assert depth.stride==(2,2) and depth.groups==n and depth.out_channels==4*n
        assert conv.in_channels==4*n and conv.out_channels==n and conv.kernel_size==(1,1)
        assert conv.bias is None and conv.groups==1
        with torch.random.fork_rng(devices=[]):
            replacement=nn.Conv2d(6*n,n,1,bias=False)
        replacement.weight.zero_()
        replacement.weight[:,:4*n].copy_(conv.weight)
        m[0]=Local(depth,kind)
        block.conv=replacement
    net.yaml.update(steel_architecture="cosection",detail=kind)
    assert sum(p.numel()for p in net.parameters())==count+EXTRA_PARAMETERS
    return net
