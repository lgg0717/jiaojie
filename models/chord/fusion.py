"""Keep the entire feature fusion path intact. Compress only backbone and localization towers."""
import copy
import torch
from torch import nn
from models.section.filters import eligible,weight_and_scale
from models.steel import build_detector
from ultralytics.nn.modules import Conv


def layout(network):
    result={}
    for name,block in eligible(network).items():
        index=int(name.split(".")[1])
        if index>=11 and index<23:
            continue
        if index==23:
            assert name.startswith("model.23.cv2.")
            result[name]=2
        else:
            result[name]=3 if index==7 else 4
    assert len(result)==17 and sum(r==3 for r in result.values())==1 and sum(r==2 for r in result.values())==6
    return result


def spatial(w,sd,cov,rank):
    """Per-plane least squares. Minimize error scaled by the BN standard deviation."""
    assert w.dtype==sd.dtype==cov.dtype==torch.float64
    c=.5*(cov+cov.transpose(1,2))
    ridge=(torch.diagonal(c,dim1=1,dim2=2).mean(1)*1.e-6).clamp_min(1.e-12)
    gram=c+torch.eye(9,dtype=c.dtype)[None]*ridge[:,None,None]
    low=torch.linalg.cholesky(gram)
    normalized=w/sd[None,:,None]
    m=normalized@low
    _,basis=torch.linalg.eigh(m.mT@m)
    v=basis[:,:,-rank:]
    read=torch.linalg.solve_triangular(low.mT,v,upper=True).mT
    mix=(w@low)@v
    balance=(mix.norm(dim=1).clamp_min(1.e-14)/read.norm(dim=2).clamp_min(1.e-14)).sqrt()
    read=read*balance[:,:,None]
    mix=mix/balance[:,None,:]
    reduced=mix@read
    assert reduced.isfinite().all()
    return read,mix,reduced


@torch.no_grad()
def assemble(parent,moments=None,dense=False):
    network=copy.deepcopy(parent)
    plan=layout(parent)
    for key,rank in plan.items():
        source=parent.get_submodule(key)
        conv=source.conv
        a,b=conv.in_channels,conv.out_channels
        assert conv.bias is None and conv.padding==(1,1) and conv.dilation==(1,1) and conv.groups==1
        if moments is not None:
            read,mix,approx=spatial(*weight_and_scale(source),moments[key]["full"],rank)
            if dense:
                network.get_submodule(key).conv.weight.copy_(approx.transpose(0,1).reshape_as(conv.weight))
                continue
        first=nn.Conv2d(a,a*rank,3,stride=conv.stride,padding=1,groups=a,bias=False)
        second=Conv(a*rank,b,1,1,act=copy.deepcopy(source.act))
        second.bn=copy.deepcopy(source.bn).cpu()
        if moments is not None:
            first.weight.copy_(read.reshape_as(first.weight))
            second.conv.weight.copy_(mix.permute(1,0,2).reshape_as(second.conv.weight))
        block=nn.Sequential(first,second).to(device=conv.weight.device,dtype=conv.weight.dtype)
        for prop in ("i","f","type"):
            if hasattr(source,prop):
                setattr(block,prop,getattr(source,prop))
        block.np=sum(x.numel() for x in block.parameters())
        where,k=key.rsplit(".",1)
        setattr(network.get_submodule(where),k,block)
    if not dense:
        network.yaml["steel_architecture"]="intact_neck"
    return network


def new_model(nc,compact=True):
    full=build_detector("r0",nc)
    return assemble(full) if compact else full


@torch.no_grad()
def convert(parent,moments):
    return assemble(parent,moments),assemble(parent,moments,True)


def verify_model(net,nc,compact=True):
    assert net.yaml["steel_architecture"]==("intact_neck" if compact else "r0")
    assert len(net.model)==24
    head=net.model[-1]
    assert head.nc==nc and head.f==[16,19,22] and head.reg_max==16
    assert head.stride.tolist()==[8.,16.,32.]
    assert not any(hasattr(m,"teacher") or m._forward_hooks for m in net.modules())
    n=sum(p.numel() for p in net.parameters())
    expected={6:2591010,10:2591790}[nc]-(652416 if compact else 0)
    assert n==expected,(n,expected)
    if compact:
        seen=0
        for name,b in net.named_modules():
            if type(b)!=nn.Sequential or len(b)!=2 or type(b[0])!=nn.Conv2d or type(b[1])!=Conv:
                continue
            i=int(name.split(".")[1])
            assert i<11 or i==23
            stride=2 if i==23 else (3 if i==7 else 4)
            assert b[0].out_channels==b[0].in_channels*stride==b[1].conv.in_channels
            assert b[0].groups==b[0].in_channels
            seen+=1
        assert seen==17,seen
    return n
