"""Fixed, generic depthwise conversion. The transverse constraint from the failed pilot is never used."""
import torch
from models.steel import build_detector
from models.section.filters import MULT,deploy,inventory,eligible,solve,weight_and_scale


def new_model(nc,compact):
    dense=build_detector("r0",nc)
    if not compact:
        return dense
    placeholder={}
    for key,m in eligible(dense).items():
        a,b=m.conv.in_channels,m.conv.out_channels
        placeholder[key]=dict(read=torch.zeros(a,MULT,9),mix=torch.zeros(a,b,MULT))
    return deploy(dense,placeholder)


def convert(net,stats):
    """Unconstrained all-position spatial LS conversion, with no label, direction or rank selection."""
    weights={}
    for k,m in eligible(net).items():
        c=stats[k]["full"]
        weights[k]=solve(*weight_and_scale(m),c,torch.zeros_like(c),constrained=False)
        assert weights[k]["protected"]==0 and weights[k]["valid"]==0
    return deploy(net,weights),deploy(net,weights,dense=True)


def verify_model(model,nc,compact):
    assert model.yaml["steel_architecture"]==("section" if compact else "r0")
    if compact:
        assert len(inventory(model))==27
    assert len(model.model)==24
    head=model.model[-1]
    assert head.nc==nc and head.f==[16,19,22] and head.reg_max==16
    assert head.stride.tolist()==[8.,16.,32.] and all(t[-1].out_channels==64 for t in head.cv2)
    assert all(t[-1].out_channels==nc for t in head.cv3)
    assert not any(hasattr(x,"teacher") or x._forward_hooks for x in model.modules())
    return sum(x.numel() for x in model.parameters())
