"""Reflection-constrained center/span decoding inside a single detection head, upstream of NMS."""
from .sections import Section,N,M,K,TRI
import torch
from torch import nn
import torch.nn.functional as F

TYPES=("paired","diagonal","blind","exchange","free","means","separate")
ARMS=("full","diagonal","blind","exchange","free","means","separate",
      "position","score","no_prior","no_quality","translation","extent")

def sat(x):return x/(1+x.abs())

class Interval(nn.Module):
    def __init__(self,window,hw,kind="paired"):
        super().__init__()
        assert kind in TYPES
        self.kind=kind
        self.section=Section(window,hw)
        self.register_buffer("c",torch.linspace(-.20,.20,9))
        self.register_buffer("e",torch.linspace(-.36,.36,9))
        # One shared projection. Image input is sampled once; no external feature extractor.
        self.fc=nn.Sequential(nn.Linear(2*TRI+18,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,81))

    def features(self,im,xyxy,p):
        a,rms=self.section(im,xyxy)
        return self.condition(a,rms,xyxy,p)

    def condition(self,a,rms,box,p):
        wh=(box[...,2:]-box[...,:2]).clamp_min(1.)
        win=self.section.window
        span=win[2:]-win[:2]
        left=(box[...,:2]-win[:2])/wh
        right=(win[2:]-box[...,2:])/wh
        frac=wh/span
        aspect=torch.log(wh)
        shape=sat(aspect-aspect.flip(-1))
        pp=p.expand_as(wh)
        sides=torch.stack((sat(left),sat(right),sat(left*24),sat(right*24),
             (-left).relu().clamp_max(.3)*3,(-right).relu().clamp_max(.3)*3),-1)
        lo=(2*frac-1).clamp(-1,1)
        constants=torch.stack((shape,shape.abs(),lo,lo.flip(-1),frac.log().clamp(-5,1)*.5,
                      frac.flip(-1).log().clamp(-5,1)*.5,pp,pp.square(),sat((pp-.50)*4),
                      .5*(aspect-4.),.5*(aspect.flip(-1)-4.)), -1)
        return a,rms,sides,constants

    def logits(self,features):
        a,rms,sides,const=features
        if self.kind=="diagonal":a=a*self.section.diagonal
        if self.kind=="means":a=torch.cat((a[...,:TRI],a[...,TRI:]*0),-1)
        if self.kind=="blind":a=a*0;rms=rms*0
        if self.kind=="exchange":a=a.flip(-2);rms=rms.flip(-2)
        meta=torch.cat((const,sat(rms*32)),dim=-1)
        forward=torch.cat((a,sides,meta),-1)
        if self.kind=="free":
            return self.fc(forward).unflatten(-1,(9,9))
        back=torch.cat((a.index_select(-1,self.section.reversed),sides.unflatten(-1,(3,2)).flip(-1).flatten(-2),meta),-1)
        both=self.fc(torch.stack((forward,back),0)).unflatten(-1,(9,9))
        z=(both[0]+both[1].flip(-2))*.5
        if self.kind=="separate":
            z=z.mean(-1,keepdim=True)+z.mean(-2,keepdim=True)
        return z

    def distribution(self,z):
        return z.flatten(-2).softmax(-1).unflatten(-1,(9,9))

    def estimate(self,q):
        return (q.sum(-1)*self.c).sum(-1),(q.sum(-2)*self.e).sum(-1)

    def objective(self,z,targets,weight):
        # Each axis endpoint pair has one adjacent-bin distribution on a 2-D lattice.
        u=targets[...,0].clamp(-.20,.20)
        v=targets[...,1].clamp(-.36,.36)
        aa=(1-(u.unsqueeze(-1)-self.c).abs()/.05).relu()
        bb=(1-(v.unsqueeze(-1)-self.e).abs()/.09).relu()
        label=aa.unsqueeze(-1)*bb.unsqueeze(-2)
        ce=-(label.flatten(-2)*z.flatten(-2).log_softmax(-1)).sum(-1)
        a,b=self.estimate(self.distribution(z))
        center=F.smooth_l1_loss(a,u,beta=.02,reduction="none")
        width=F.smooth_l1_loss(b,v,beta=.04,reduction="none")
        return ((ce+8*center+4*width)*weight).mean()

    def statistics(self,q,u,v,wh):
        # Expected 1-D IoUs of each decoded interval with the joint center/width lattice.
        w0=v.exp()[...,None,None]
        m0=u[...,None,None]
        span=self.e.exp()
        at=self.c[:,None]
        cross=((m0+.5*w0).minimum(at+.5*span)-(m0-.5*w0).maximum(at-.5*span)).relu()
        agreement=(q*cross/(w0+span-cross).clamp_min(1.e-5)).sum((-2,-1))
        strength=agreement[...,0]*agreement[...,1]
        wq=q.sum(-2)
        ratio=wh[...,0]/wh[...,1]
        # Probability mass on either long-and-narrow shape across the two span distributions.
        r=ratio[...,None,None]*(span[:,None]/span)
        fine=(wq[...,0,:,None]*wq[...,1,None,:]*((r>=4)|(r<=.25))).sum((-2,-1))
        return strength,fine

    def localize(self,y,im):
        p,ids=y[:,4:].amax(1).topk(K,dim=1,sorted=True)
        pred=y.transpose(1,2).gather(1,ids.unsqueeze(-1).expand(-1,-1,y.shape[1]))
        center=pred[...,:2];wh=pred[...,2:4].clamp_min(.01)
        box=torch.cat((center-wh*.5,center+wh*.5),-1)
        q=self.distribution(self.logits(self.features(im,box,p.unsqueeze(-1))))
        u,v=self.estimate(q)
        strength,thin=self.statistics(q,u,v,wh)
        return ids,p,pred,u,v,strength,thin

    def emit(self,y,data,arm="full"):
        ids,p,pred,u,v,strength,thin=data
        weight=((p-.005)/.045).clamp(0,1)
        center=pred[...,:2];wh=pred[...,2:4]
        if arm!="extent":center=center+weight.unsqueeze(-1)*u*wh
        if arm!="translation":wh=wh*(v*weight.unsqueeze(-1)).exp()
        pos=pred[...,:4] if arm=="score" else torch.cat((center,wh),-1)
        prior=0. if arm=="no_prior" else .9*thin
        quality=0. if arm=="no_quality" else 2.4*(strength-.70)
        odds=((prior+quality)*weight).exp().unsqueeze(-1)
        prob=pred[...,4:]
        score=prob if arm=="position" else (prob*odds)/(1.+prob*(odds-1.))
        rows=torch.cat((pos,score),-1)
        return y.scatter(2,ids[:,None].expand(-1,y.shape[1],-1),rows.transpose(1,2))

    def forward(self,y,im):
        return self.emit(y,self.localize(y,im))
