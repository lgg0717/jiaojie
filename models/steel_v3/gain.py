"""One-pass short-axis bounding-box refinement using strip integrals, upstream of NMS."""
import torch
from torch import nn
from torch.nn import functional as F

K = 64
N = 41
T = 23
STEP = .04
TYPES = ("gain","absolute","direct","blind","exchange")
ARMS = ("full","absolute","direct","blind","exchange","position","score","no_cost",
        "no_quality","additive","no_guard","clip","aspect")
def sat(v):
    return v / (1. + v.abs())

def lattice():
    x = torch.arange(-5,6)
    j = torch.arange(-5,5)[None,:]
    # An outward step includes [j,j+1] and an inward step removes it.
    s = ((j>=0)&(j<x[:,None])).float()-((j<0)&(j>=x[:,None])).float()
    a = torch.cartesian_prod(x,x)
    gather = torch.cat((s[a[:,0]+5],s[a[:,1]+5]),1)*STEP
    return a.float()*STEP,gather.T.contiguous()

class Gain(nn.Module):
    def __init__(self, window,hw,kind="gain"):
        super().__init__()
        assert kind in TYPES
        self.kind = kind
        def reg(k,v):
            self.register_buffer(k,torch.as_tensor(v,dtype=torch.float32))
        reg("window",window);reg("norm",[2/hw[1],2/hw[0]])
        a,g=lattice()
        reg("action",a);reg("integral",g)
        reg("charge",a.abs().sum(-1)*.04)
        reg("bins",torch.linspace(-.2,.2,21))
        t,v=torch.meshgrid(torch.linspace(-.47,.47,T),torch.linspace(-.80,.80,N),indexing="ij")
        reg("uv",torch.stack((v,t),-1))
        self.fc=nn.Sequential(nn.Linear(8*N+18,112),nn.SiLU(),nn.Linear(112,80),nn.SiLU(),nn.Linear(80,23))

    def geometry(self,box):
        lo=box[...,:2].maximum(self.window[:2]);hi=box[...,2:].minimum(self.window[2:])
        wh=hi-lo
        valid=wh.amin(-1,keepdim=True)>1.
        lo=torch.where(valid,lo,self.window[:2])
        hi=torch.where(valid,hi,self.window[:2]+2.)
        wh=hi-lo
        swap=wh[...,0:1]>wh[...,1:]
        size=torch.where(swap,wh.flip(-1),wh)
        left=(lo-self.window[:2])/wh
        right=(self.window[2:]-hi)/wh
        u=torch.where(swap,left.flip(-1),left)
        v=torch.where(swap,right.flip(-1),right)
        span=self.window[2:]-self.window[:2]
        frac=wh/span
        frac=torch.where(swap,frac.flip(-1),frac)
        return lo,hi,swap,size,u,v,frac,valid

    def measure(self,images,geo):
        lo,hi,swap,*_=geo
        p=swap if self.kind!="exchange" else ~swap
        uv=torch.where(p[...,None,None,:],self.uv.flip(-1),self.uv)
        grid=((lo+hi)*.5)[:,:,None,None,:]+(hi-lo)[:,:,None,None,:]*uv
        grid=grid.maximum(self.window[:2]+.5).minimum(self.window[2:]-.5)
        b,k=lo.shape[:2]
        patch=F.grid_sample(images[:,:1].float(),(grid*self.norm-1.).reshape(b,k*T,N,2),
                    mode="bilinear",align_corners=False,padding_mode="border").reshape(b,k,T,N)
        centered=patch-patch.mean(-1,keepdim=True)
        var=centered.square().mean(-1,keepdim=True)
        r=centered*torch.rsqrt(var+(4/255.)**2)
        # For each lateral coordinate, measure persistence, texture and gradient along the box.
        av=r.mean(-2)
        energy=r.square().mean(-2)
        rough=(r[...,1:,:]-r[...,:-1,:]).abs().mean(-2)
        edge=(r[...,2:]-r[...,:-2]).abs().mean(-2)
        curve=(r[...,2:]+r[...,:-2]-2*r[...,1:-1]).abs().mean(-2)
        signed=(av[...,2:]-av[...,:-2]).abs()
        m=torch.stack((av.abs(),r.abs().mean(-2),(energy+.0001).sqrt(),
                  (energy-av.square()).clamp_min(0).sqrt(),rough,F.pad(edge,(1,1)),
                  F.pad(curve,(1,1)),F.pad(signed,(1,1))),-2)
        vis=torch.stack((m,m.flip(-1)),-3).flatten(-2)
        light=var.mean(-2).sqrt()
        if self.kind=="blind":vis=vis*0;light=light*0
        return vis,light

    def features(self,im,geo,p):
        lo,hi,swap,size,u,v,frac,valid=geo
        appearance,rms=self.measure(im,geo)
        cuts=torch.cat((u[...,:1],v[...,:1]),-1)
        ends=torch.cat((u[...,1:],v[...,1:]),-1)
        side=torch.stack((sat(cuts),sat(cuts*20),sat(cuts.flip(-1)),sat(cuts.flip(-1)*20)),-1)
        mn=ends.amin(-1,keepdim=True);mx=ends.amax(-1,keepdim=True)
        ar=size[...,1:]/size[...,:1]
        common=torch.cat((sat(mn),sat(mn*20),sat(mx),sat(mx*20),2*frac-1,
                 (size.log()-4.)*.5,sat(ar.log()),sat((ar-4.)*2.),p,p.square(),
                 sat((p-.30)*4),sat(rms*32)),dim=-1)
        return torch.cat((appearance,side,common.unsqueeze(-2).expand_as(appearance[...,:14])),-1)

    def gain(self,out,arm):
        raw=out[...,:21]
        if self.kind=="direct":
            delta=(raw.softmax(-1)*self.bins).sum(-1)
            return delta
        if self.kind=="absolute":
            q=raw[...,::2].sigmoid()
            x=q-q[...,5:6]
            change=(x[...,0,:,None]+x[...,1,None,:]).flatten(-2)
        else:
            num=raw[...,:10].tanh().flatten(-2) @ self.integral
            den=raw[...,10:20].sigmoid().flatten(-2) @ self.integral
            change=num if arm=="additive" else num/(1.+den)
        if arm=="no_guard":
            # Direct maximum without the movement price or shrinkage to identity.
            return self.action[change.argmax(-1)]
        w=(change-self.charge).relu().square().square()
        return (w @ self.action)/(w.sum(-1,keepdim=True)+.01**4)

    def localize(self,y,im):
        p,ids=y[:,4:].amax(1).topk(K,dim=1,sorted=True)
        pred=y.transpose(1,2).gather(1,ids.unsqueeze(-1).expand(-1,-1,y.shape[1]))
        cent=pred[...,:2];half=pred[...,2:4]*.5
        geo=self.geometry(torch.cat((cent-half,cent+half),-1))
        p=p.unsqueeze(-1)
        out=self.fc(self.features(im,geo,p))
        return ids,p,pred,geo,out

    def emit(self,y,data,arm="full"):
        ids,p,pred,geo,out=data
        lo,hi,swap,size,u,v,frac,valid=geo
        ar=size[...,1:]/size[...,:1]
        active=((p-.003)/.047).clamp(0,1)*valid
        raw=pred[...,:4]
        weight=active*((ar-1.5)/1.5).clamp(0,1)
        if arm=="score":
            loc=raw
        elif arm in ("clip","aspect"):
            loc=torch.cat(((lo+hi)*.5,hi-lo),-1)
        else:
            change=self.gain(out,arm)*weight*size[...,:1]
            a,b=change[...,:1],change[...,1:]
            left=(lo-torch.cat((a*(~swap),a*swap),-1)).maximum(self.window[:2])
            right=(hi+torch.cat((b*(~swap),b*swap),-1)).minimum(self.window[2:])
            loc=torch.cat(((left+right)*.5,right-left),-1)
        loc=torch.where(active>0,loc,raw)
        orig=pred[...,4:]
        if arm in ("position","clip"):prob=orig
        else:
            q=out[...,21:].mean(-2).sigmoid()
            rate=active*.35
            ratio=(((q[...,:1].clamp_min(.002).log()-p.clamp_min(.001).log())*rate).exp()).clamp(.5,2.)
            base=orig if arm in ("aspect","no_quality") else orig*ratio
            if arm=="no_cost":prob=base
            else:
                thin=q[...,1:] if arm!="aspect" else 1./(1.+(4./ar)**6)
                extra=active*2*thin
                prob=(base*(1+extra))/(1.+base*extra)
        values=torch.cat((loc,prob),-1)
        return y.scatter(2,ids[:,None].expand(-1,y.shape[1],-1),values.transpose(1,2))

    def forward(self,y,im):
        return self.emit(y,self.localize(y,im))
