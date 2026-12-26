"""Compress the spatial response of each input plane with one protected transverse direction."""
from copy import deepcopy
from torch import nn
import torch
from ultralytics.nn.modules import Conv
from models.subspace.operators import eligible

MULT=4
MODES=("section","standard")


def weight_and_scale(block):
    w=block.conv.weight.detach().cpu().double().flatten(2).transpose(0,1).contiguous()
    sd=(block.bn.running_var.detach().cpu().double()+block.bn.eps).sqrt()
    assert w.shape[-1]==9 and w.shape[1]==len(sd) and (sd>0).all()
    return w,sd


def energy(w,stat):
    """Per-plane, then output channel sum of E[(w @ x)^2], with no between-plane terms."""
    assert w.ndim==stat.ndim==3 and stat.shape==(len(w),9,9)
    return float(((w@stat)*w).sum())


def solve(w,scale,C,D,constrained=True):
    assert C.shape==D.shape==(len(w),9,9)
    assert C.dtype==D.dtype==w.dtype==torch.float64
    eye=torch.eye(9,dtype=C.dtype)
    C=.5*(C+C.transpose(-1,-2))
    D=.5*(D+D.transpose(-1,-2))
    reg=(C.diagonal(dim1=1,dim2=2).mean(1)*1.e-6).clamp_min(1.e-12)
    L=torch.linalg.cholesky(C+eye[None]*reg[:,None,None])
    eig,v=torch.linalg.eigh(D)
    physical=v[:,:,-1:]
    norm=torch.linalg.solve_triangular(L,physical,upper=False)
    norm=norm/norm.norm(dim=1,keepdim=True).clamp_min(1.e-24)
    normalized=w/scale[None,:,None]
    matrix=normalized@L
    tied=(eig[:,-1]>0)&bool(constrained)
    # Each 9-D input patch is handled independently. Projecting out the required
    # direction leaves a rank-three problem orthogonal to the fixed response.
    basis=torch.empty((len(w),MULT,9),dtype=w.dtype)
    for keep,width in ((tied,3),(~tied,4)):
        if not keep.any():
            continue
        cur=matrix[keep]
        u=norm[keep]
        if width==3:
            cur=cur-(cur@u)@u.transpose(1,2)
        # The symmetric 9 x 9 solve also handles rectangular output widths.
        val,right=torch.linalg.eigh(cur.transpose(1,2)@cur)
        A=right[:,:,-width:].transpose(1,2)
        if width==3:
            # In rank-deficient planes complete the basis without moving the first direction.
            tmp=torch.cat((u,A.transpose(1,2)),dim=2)
            A=torch.linalg.qr(tmp,mode="reduced")[0].transpose(1,2)
        basis[keep]=A
    torch.testing.assert_close(basis@basis.transpose(1,2),torch.eye(MULT,dtype=w.dtype).expand(len(w),-1,-1),atol=5.e-12,rtol=5.e-12)
    # In the raw, pre-BN coordinates, W' = W L Q^T Q L^{-1}.
    read=torch.linalg.solve_triangular(L.transpose(1,2),basis.transpose(1,2),upper=True).transpose(1,2)
    mix=(w@L)@basis.transpose(1,2)
    # Balance each filter pair without changing their product.
    balance=(mix.norm(dim=1).clamp_min(1.e-14)/read.norm(dim=2).clamp_min(1.e-14)).sqrt()
    read=read*balance[:,:,None]
    mix=mix/balance[:,None,:]
    estimate=mix@read
    assert estimate.isfinite().all()
    diff=(w-estimate)@physical
    if tied.any():
        torch.testing.assert_close(diff[tied],torch.zeros_like(diff[tied]),atol=1.e-9,rtol=0)
    return dict(read=read,mix=mix,estimate=estimate,direction=physical,
           valid=int((eig[:,-1]>0).sum()),protected=int(tied.sum()),mode_error=float(diff.abs().max()),
           response_energy=float(((w@physical)**2).sum()),mode_error_energy=float((diff**2).sum()),
           objective=float((((w-estimate)/scale[None,:,None]@L)**2).sum()),
           variance_ratio=float((eig[:,-1]/eig.sum(-1).clamp_min(1.e-24)).mean()))


def fit(model,stats,method):
    assert method in MODES
    layers=eligible(model)
    assert set(stats)==set(layers)
    return {k:solve(*weight_and_scale(m),stats[k]["full"],stats[k]["across"],method=="section")
            for k,m in layers.items()}


@torch.no_grad()
def deploy(model,solution,dense=False):
    original=eligible(model)
    assert list(original)==list(solution)
    out=deepcopy(model)
    for name,m in original.items():
        spec=solution[name]
        source=m.conv
        a,b=source.in_channels,source.out_channels
        if dense:
            # Independent path using a single continuous 3 x 3 in place of the pair.
            out.get_submodule(name).conv.weight.copy_(spec["estimate"].transpose(0,1).reshape_as(source.weight))
            continue
        conv=nn.Conv2d(a,a*MULT,kernel_size=3,stride=source.stride,padding=1,groups=a,bias=False)
        point=Conv(a*MULT,b,1,1,act=deepcopy(m.act))
        conv.weight.copy_(spec["read"].reshape_as(conv.weight))
        point.conv.weight.copy_(spec["mix"].permute(1,0,2).reshape_as(point.conv.weight))
        point.bn=deepcopy(m.bn).cpu()
        pair=nn.Sequential(conv,point).to(device=source.weight.device,dtype=source.weight.dtype)
        for prop in ("i","f","type"):
            if hasattr(m,prop):
                setattr(pair,prop,getattr(m,prop))
        pair.np=sum(p.numel() for p in pair.parameters())
        parent,key=name.rsplit(".",1)
        setattr(out.get_submodule(parent),key,pair)
    if not dense:
        out.yaml["steel_architecture"]="section"
        out.yaml["spatial_decomposition"]=list(original)
        out.yaml["spatial_multiplier"]=MULT
    out.train(model.training)
    return out


def inventory(model):
    assert model.yaml["steel_architecture"]=="section" and model.yaml["spatial_multiplier"]==MULT
    names=model.yaml["spatial_decomposition"]
    assert len(names)==len(set(names))==27
    for key in names:
        conv,point=model.get_submodule(key)
        assert type(conv)==nn.Conv2d and type(point)==Conv
        assert conv.groups==conv.in_channels and conv.out_channels==conv.groups*MULT
        assert conv.kernel_size==(3,3) and conv.padding==(1,1) and conv.bias is None
        assert point.conv.kernel_size==(1,1) and point.conv.in_channels==conv.out_channels
    return names
