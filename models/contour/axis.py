"""Shared opposing-side regression from two rectangular profiles, without class or source inputs."""
from torch import nn
import torch
import torch.nn.functional as F


class AxisEstimator(nn.Module):
    """Positive shifts point inward. Each side sees its own signal and the opposite side in reverse."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv1d(8,16,3,padding=1,bias=False),nn.BatchNorm1d(16),nn.SiLU(),
            nn.Conv1d(16,16,3,padding=1,bias=False),nn.BatchNorm1d(16),nn.SiLU(),
            nn.Conv1d(16,8,3,padding=1,bias=False),nn.BatchNorm1d(8),nn.SiLU(),
            nn.AvgPool1d(5,stride=4))
        self.read = nn.Sequential(nn.Linear(72*2+5,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),
                                  nn.Linear(16,2))
        self.register_buffer("axis",torch.tensor([0.,1.,0.,1.]))
        self.register_buffer("opposite",torch.tensor([2,3,0,1]))

    def forward(self,profile,margin,ratio):
        """
        profile: (N,2,37,8) short, long. margin, ratio: (N,4) in canonical order.
        ratio is predicted side length relative to the available image span on that axis.
        """
        n = profile.shape[0]
        both = torch.cat((profile,profile.flip(2)),1)
        sides = self.encode(both.transpose(2,3).reshape(n*4,8,37)).reshape(n,4,72)
        aspect = torch.log(ratio.clamp_min(.005))
        opposite = self.opposite
        geom = torch.stack((margin.clamp(-.5,.5),margin[:,opposite].clamp(-.5,.5),aspect,
                            aspect[:,[1,0,3,2]],self.axis[None].expand(n,-1)),-1)
        pred = self.read(torch.cat((sides,sides[:,opposite],geom),-1))
        # Correct near a visible edge around the valid image, even when the raw box exceeds it.
        d = .18*torch.tanh(pred[...,0]) + torch.relu(-margin).clamp_max(.25)
        sigma = .01+.08*F.softplus(pred[...,1])
        return d,sigma

    @staticmethod
    def objective(d,sigma,target):
        e = ((target-d).square()+1e-5).sqrt()
        return (e/sigma+sigma.log()+4.*e).mean()


def canonical(x,flip):
    return torch.where(flip[:,None],x[:,[1,0,3,2]],x)


def inputs(profile,box,window,flip):
    s = (box[:,2:]-box[:,:2]).clamp_min(.01).repeat(1,2)
    span = (window[:,2:]-window[:,:2]).repeat(1,2)
    margin = (box-window)*s.new_tensor([1,1,-1,-1])/s
    return profile,canonical(margin,flip),canonical(s/span,flip)
