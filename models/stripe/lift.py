"""Map directional stripe evidence to two mutually orthogonal, zero-sum modes of a grayscale RGB stem."""
from math import sqrt
from torch import nn
from models.stripe.response import torch,signed

# 4 line averages (17 + 33 taps in two directions), 3 comparisons and one subtraction per line,
# 2 additions/halvings of two scales, RGB mean, two signed square roots, and the linear combination.
# Count one operation for each primitive including a comparison, division and square root.
COST=dict(averages=100,clamp_subtract=16,combine_scales=4,mean=3,root=8,project=7)
OPS_PER_PIXEL=sum(COST.values())
SIDE_OPS=640**2*OPS_PER_PIXEL


def encode(gray,h,v):
    # e=(1,1,1), u=sqrt(3/2)(1,-1,0), v=sqrt(1/2)(1,1,-2).
    # The basis has U^T U = 3I, so the grayscale coordinate has its original gradient scale.
    a=h*sqrt(1.5)
    b=v*sqrt(.5)
    y=gray+b
    return torch.cat((y+a,y-a,gray-2.*b),dim=1)


def expand(response):
    # Dark and bright bands receive the same magnitude transform. The input is data.
    return torch.sign(response)*torch.sqrt(torch.abs(response).clamp_min(torch.finfo(response.dtype).tiny))


class DirectionalGray(nn.Module):
    """No input-dependent statistics, ground truth, learned parameters or fitted running buffers."""
    def __init__(self,enabled=True):
        super().__init__()
        self.enabled=enabled

    def forward(self,img):
        if not self.enabled:
            return img
        with torch.autocast(device_type=img.device.type,enabled=False):
            gray=img.float().mean(dim=1,keepdim=True)
            h,v=signed(gray)
            feat=encode(gray,expand(h),expand(v))
        return feat.to(img.dtype)


@torch.no_grad()
def add_input(network,enabled=True,reset=True):
    """With equal stem weights on the three colors, the two new modes cancel exactly in real arithmetic."""
    old=network.model[0]
    assert type(old.conv)==nn.Conv2d and old.conv.in_channels==3 and old.conv.groups==1 and old.conv.bias is None
    if reset:
        avg=old.conv.weight.mean(dim=1,keepdim=True)
        old.conv.weight.copy_(avg.expand_as(old.conv.weight))
    wrap=nn.Sequential(DirectionalGray(enabled),old)
    for field in ("f","i","type","np"):
        if hasattr(old,field):
            setattr(wrap,field,getattr(old,field))
    wrap.type="DirectionalGray + Conv" if enabled else "Gray + Conv"
    wrap.train(old.training)
    network.model[0]=wrap
    network.yaml["directional_preprocessing"]=enabled
    return network


def kernels(net):
    """Return effective coefficients mapping Y, the horizontal response and the vertical response."""
    conv=net.model[0][1].conv
    w=conv.weight.float()
    return w.sum(1),(w[:,0]-w[:,1])*sqrt(1.5),(w[:,0]+w[:,1]-2*w[:,2])*sqrt(.5)
