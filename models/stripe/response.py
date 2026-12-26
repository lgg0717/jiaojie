"""Image-only directional response. The original grayscale plane remains recoverable."""
import torch
import torch.nn.functional as F

RADII=(8,16)


def line(x,r):
    """Average along x, compare against BOTH flanks at equal y distance. Replicate outside input."""
    local=F.avg_pool2d(F.pad(x,(r,r,0,0),mode="replicate"),(1,2*r+1),stride=1)
    z=F.pad(local,(0,0,r,r),mode="replicate")
    up=z[:,:,:-2*r]
    down=z[:,:,2*r:]
    return local-torch.minimum(torch.maximum(local,torch.minimum(up,down)),torch.maximum(up,down))


def signed(x):
    """Positive for a bright stripe and negative for a dark stripe. Monotone profiles give zero."""
    assert x.ndim==4 and x.shape[1]==1
    vx=x.transpose(-1,-2)
    horizontal=(line(x,8)+line(x,16))*.5
    vertical=(line(vx,8)+line(vx,16)).transpose(-1,-2)*.5
    return horizontal,vertical
