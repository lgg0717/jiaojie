"""A two-bin-reference distribution decoder. No image or dataset input, no change to NMS."""
from __future__ import annotations
import torch
from torch import nn

KINDS=("residual","variance","peaks","geometry","swapped")
ARMS=("full","variance","peaks","geometry","swapped","neutral","position","score")

def spread(probs,kind):
    # Each last dimension is the 16-bin distribution of ONE of the four offsets.
    # The same two-bin reference is used for horizontal and vertical directions.
    j=torch.arange(16,device=probs.device,dtype=probs.dtype)
    mean=(probs*j).sum(-1)
    if kind=="geometry":
        return mean,mean*0,mean*0
    if kind=="peaks":
        a,b=probs.topk(2,dim=-1).values.unbind(-1)
        return mean,1-a,1-a-b
    z=j-mean.unsqueeze(-1)
    if kind=="variance":
        return mean,(probs*z.square()).sum(-1).sqrt(),(probs*z.abs()*z).sum(-1)
    assert kind in ("residual","swapped")
    x=j-mean.floor().unsqueeze(-1)
    floorless=(probs*x*(x-1)).sum(-1).clamp_min(0)
    signed=(probs*(x-x.clamp(0,1))).sum(-1)
    return mean,floorless.sqrt(),signed

def norm(x):return x/(1+x.abs())
def other(t):return torch.cat((t[...,2:],t[...,:2]),-1)
def both(t):return torch.cat((t,t),-1)
def sides(t):return t[...,:2]+t[...,2:]

def basis(box,probs,step,p,window,kind):
    """Last dimensions are xyxy, (4,16), singleton stride and singleton probability."""
    step=step.expand_as(p)
    left=box[...,:2];right=box[...,2:]
    wh=(right-left).clamp_min(1.)
    raw=both(wh)
    outer=both(wh.flip(-1))
    wh0=(window[...,2:]-window[...,:2]).clamp_min(1.)
    fraction=raw/both(wh0)
    margin=torch.cat((left-window[...,:2],window[...,2:]-right),-1)
    edge=norm(8*margin/both(wh0))
    near=(1-16*margin.abs()/both(wh0)).relu()
    full=((fraction-.70)/.30).clamp(0,1)
    shape=(raw-outer)/(raw+outer)
    short=(shape<0).float()
    high=(shape.abs()-.45).relu()*2
    mu,s,t=spread(probs,kind)
    length=both(sides(mu)).clamp_min(.5)
    anchor=mu/length-.5
    scale=norm(4*step/raw)
    axis=4*short*high
    if kind=="swapped":
        s=s.reshape(*s.shape[:-1],2,2).flip(-1).flatten(-2)
        t=t.reshape(*t.shape[:-1],2,2).flip(-1).flatten(-2)
    sig=norm(3*s/length)
    skew=norm(6*t/length)
    conf=p.expand_as(raw)
    fp=conf*conf
    one=torch.ones_like(conf)
    z=(step/32).expand_as(raw)
    extra=other(sig)
    opposite=other(edge)
    # Linear basis shared across the four sides. Translation into inward fractional shift.
    pos=torch.stack((one,z,scale,fraction,edge,opposite,near,other(near),full,shape,short,axis,anchor,
             conf,fp,conf*shape,edge*shape,edge*fraction,edge*scale,full*edge,near*shape,
             anchor*shape,anchor*scale,scale*shape,sig,extra,sig-extra,skew,other(skew),
             sig*shape,skew*shape,sig*conf,skew*conf,sig*anchor,skew*anchor,edge*sig,
             sig*scale,skew*scale,sig.square(),skew.abs(),sig*skew,other(skew)*shape),-1)
    a=shape[...,0:1].abs()
    h=(a-.45).relu()*2
    # This soft hinge is only a basis feature. Its coefficient is learned from actual positives.
    def pair(x):
        y=sides(x)
        return (.5*y.sum(-1,keepdim=True),.5*((1-2*short[...,:2])*y).sum(-1,keepdim=True))
    v,vd=pair(sig);w,wd=pair(skew.abs());b,bd=pair(skew);e,ed=pair(near)
    m,md=pair(fraction);c,cd=pair(scale);f,fd=pair(full)
    d,dd=pair((sig-other(sig)).abs())
    off,_=pair(anchor.abs())
    strength=norm(torch.logit(p.clamp(.00001,.99999))*.35)
    quality=torch.cat((p*0+1,p,p.square(),strength,step/32,a,h,h.square(),(a-.60).relu(),
            m,md,c,cd,f,fd,e,ed,off,p*a,p*h,p*m,p*c,p*f,p*e,p*off,a*m,a*c,a*f,a*e,
            v,vd,w,wd,b,bd,d,dd,v.square(),w.square(),p*v,p*w,p*b,p*d,v*a,vd*a,w*a,b*a,
            v*c,v*m,v*e,v*f,vd*c,d*a),-1)
    return pos,quality

def move(box,x,weight,p):
    wh=box[...,2:]-box[...,:2]
    shift=(x@weight).clamp(-.12,.12)*((p-.002)*40).clamp(0,1)
    return box+shift*torch.cat((wh,-wh),-1)

def logit_delta(q,w,p):
    # A bounded log-odds *difference* from the detector. Entries below .002 are unchanged.
    return .8*(q@w).unsqueeze(-1).clamp(-2.5,2.5)*((p-.002)*50).clamp(0,1)

class Decode(nn.Module):
    def __init__(self,arm,position,quality,window):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.kind=arm if arm in KINDS else "residual"
        self.register_buffer("position",torch.as_tensor(position,dtype=torch.float32))
        self.register_buffer("quality",torch.as_tensor(quality,dtype=torch.float32))
        self.register_buffer("window",torch.as_tensor(window,dtype=torch.float32))

    def forward(self,y,raw,step):
        from ultralytics.utils.ops import xywh2xyxy
        d=raw["boxes"].transpose(1,2).float().unflatten(-1,(4,16)).softmax(-1)
        p=y[:,4:].amax(1).unsqueeze(-1).float()
        xywh=y[:,:4].transpose(1,2).float()
        box=xywh2xyxy(xywh)
        a,q=basis(box,d,step,p,self.window,self.kind)
        if self.arm!="score":
            bb=move(box,a,self.position,p)
            z=torch.cat(((bb[...,:2]+bb[...,2:])*.5,bb[...,2:]-bb[...,:2]),-1)
            xywh=torch.where(p>.002,z,xywh)
        sc=y[:,4:]
        if self.arm!="position":
            r=logit_delta(q,self.quality,p).transpose(1,2)
            s=(raw["scores"].float()+r).sigmoid()
            sc=torch.where(r!=0,s,sc)
        return torch.cat((xywh.transpose(1,2),sc),1)
