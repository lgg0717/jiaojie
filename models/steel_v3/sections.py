"""Two orthogonal sets of cross sections. No labels, source IDs or learned weights."""
import torch
from torch import nn
from torch.nn.functional import grid_sample

N=25
M=17
K=64
TRI=N*(N+1)//2

class Section(nn.Module):
    def __init__(self,window,hw):
        super().__init__()
        self.register_buffer("window",torch.tensor(window,dtype=torch.float32))
        self.register_buffer("wh",torch.tensor(hw[::-1],dtype=torch.float32))
        x,y=torch.meshgrid(torch.linspace(-.46,.46,M),torch.linspace(-.90,.90,N),indexing="ij")
        self.register_buffer("uv",torch.stack([torch.stack((y,x),-1),torch.stack((x,y),-1)]))
        rr,cc=torch.triu_indices(N,N)
        self.register_buffer("tri",rr*N+cc)
        self.register_buffer("diagonal",(rr==cc).float().repeat(2))
        positions=torch.full((N,N),-1,dtype=torch.long)
        positions[rr,cc]=torch.arange(TRI)
        mirror=positions[N-1-cc,N-1-rr]
        assert torch.equal(mirror[mirror],torch.arange(TRI))
        self.register_buffer("reversed",torch.cat((mirror,mirror+TRI)))

    def patches(self,image,box):
        # box (B,K,4) in canvas pixels with edges at pixel boundaries, centered at half pixels.
        middle=(box[...,:2]+box[...,2:])*.5
        wh=(box[...,2:]-box[...,:2]).clamp_min(1.)
        grid=middle[:,:,None,None,None,:]+wh[:,:,None,None,None,:]*self.uv
        grid=grid.maximum(self.window[:2]+.5).minimum(self.window[2:]-.5)
        grid=grid*(2/self.wh)-1
        b,k=box.shape[:2]
        return grid_sample(image[:,:1].float(),grid.reshape(b,k*2*M,N,2),align_corners=False,
                            padding_mode="border",mode="bilinear").reshape(b,k,2,M,N)
    def matrices(self,r):
        x=r-r.mean(-1,keepdim=True)
        v=x.square().mean(-1,keepdim=True)
        z=x*torch.rsqrt(v+(4./255.)**2)
        u=z.mean(-2,keepdim=True)
        mean=u.transpose(-1,-2)*u
        t=z-u
        residual=(t.transpose(-1,-2)@t)/M
        return mean,residual,v.mean(-2).sqrt()
    def forward(self,image,box):
        mean,residual,rms=self.matrices(self.patches(image,box))
        a=torch.cat([z.flatten(-2).index_select(-1,self.tri) for z in (mean,residual)],-1)
        # Smooth signed square root for second-order descriptors.
        return a*torch.rsqrt(a.abs()+.02),rms
