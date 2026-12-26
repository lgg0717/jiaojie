"""Compact sparse side readout. Inputs are NMS rows, the content bounds and (optionally) a luminance thumbnail."""
import numpy as np
from models.contour import forest
from . import priority

K=24
MIN=.008
SIGN=np.array([1,1,-1,-1],np.float32)
SIDE=np.array([0,1,0,1])
SWAP=np.array([1,0,1,0])
OPP=np.array([2,3,0,1])
ALONG=np.linspace(.075,.925,11,dtype=np.float64)
ACROSS=np.array([-.30,-.2,-.125,-.075,-.025,.025,.075,.125,.20,.30,.45])
WIDTH=10

def sparse(image,idx,bounds,box,width):
    """Bilinear sampling along four sides. Border replication is deterministic on all platforms."""
    n=len(box)
    def pixel(v,limit=200):
        v=np.clip(v-.5,0.,limit-1.)
        i=v.astype(np.int32)
        return i,np.minimum(i+1,limit-1),v-i
    x0,y0,x1,y1=bounds
    sx=200./(x1-x0);sy=200./(y1-y0)
    base=(box-np.tile([x0,y0],2))*np.tile([sx,sy],2)
    size=width*np.tile([sx,sy],2)
    u=base[...,None]+(SIGN*size)[...,None]*ACROSS
    v=base[:,[1,0,1,0],None]+size[:,SWAP,None]*ALONG
    a,b,t=pixel(u[...,None])
    c,d,s=pixel(v[:,:,None,:])
    ids=idx[:,None,None,None]
    # indexing the same number of samples on each side keeps the statistics symmetric
    def take(i,j):
        return np.where((SIDE==0)[None,:,None,None],image[ids,j,i],image[ids,i,j])
    z=(1.-s)*((1.-t)*take(a,c)+t*take(b,c))+s*((1.-t)*take(a,d)+t*take(b,d))
    assert z.shape==(n,4,len(ACROSS),len(ALONG))
    # Local background is a column-wise line fitted to the two outer samples.
    z=z-z[:,:,:1,:]-(z[:,:,1:2,:]-z[:,:,:1,:])*((ACROSS+.3)*10.)[None,None,:,None]
    scale=4+z.std(axis=(2,3),keepdims=True)
    q=z/scale
    grad=np.diff(q,axis=2)
    jump=np.abs(grad).mean(-1)
    inner=q[:,:,5:,:].mean(2)
    spread=inner.std(-1)
    bias=np.abs(inner.mean(-1))
    slope=np.abs(grad.mean(-1))
    center=jump[:,:,4]
    peak=jump.argmax(-1)/9.
    # Reversal of the orthogonal axis does not change these means or deviations.
    f=np.concatenate((np.abs(q.mean(-1)),q.std(-1),jump,slope,
                     np.stack((spread,bias,center,peak,np.log(scale[:,:,0,0])),axis=2)),axis=2)
    return f

def location(row,window,images=None):
    """Build the same small matrix for one image or for a training batch."""
    native=np.asarray(row,dtype=np.float32)
    assert native.ndim==3 and native.shape[1:]==(K,6)
    i,j=np.nonzero(native[:,:,4]>=MIN)
    n=len(i)
    if not n:return (i,j),None
    sel=native[i,j].astype(np.float64)
    b=sel[:,:4]
    p=sel[:,4]
    cls=sel[:,5].astype(np.int32)
    win=np.asarray(window,np.float64)
    extent=np.tile(win[2:]-win[:2],2)
    width=np.tile(np.maximum(b[:,2:]-b[:,:2],1.),2)
    margin=(b-win)*SIGN/width
    dist=(b-win)*SIGN/extent
    ar=priority.aspect(b)
    landscape=width[:,0]>width[:,1]
    short=((SIDE==0)[None,:]!=landscape[:,None])
    near=margin.clip(-1.,2.)
    high=native[i].astype(np.float64)
    same=high[:,:,5]==cls[:,None]
    overlap=(np.minimum(b[:,None,2:],high[:,:,2:4])-np.maximum(b[:,None,:2],high[:,:,:2])).clip(0,None).prod(2)
    area=(high[:,:,2:4]-high[:,:,:2]).prod(2)
    ov=overlap/(area+(b[:,2:]-b[:,:2]).prod(1)[:,None]-overlap+1.e-8)
    prev=np.arange(K)[None,:]<j[:,None]
    conf=high[:,:,4]
    same_best=(conf*same).max(-1)
    other_best=(conf*(~same)).max(-1)
    localized=(ov*same*prev).max(-1)
    rival=(conf*ov*(~same)).max(-1)
    t=width/extent
    base=np.stack((p,np.log(p),ar,landscape,j,same_best,other_best,p-same_best,p-other_best,
                   localized,rival,(ov*prev).max(-1),(conf*same).sum(-1),
                   t[:,0],t[:,1],width.min(1),width.max(1),near.min(1),near.max(1)),axis=1)
    cat=np.arange(WIDTH)[None,:]==cls[:,None]
    scalars=np.stack((near,dist.clip(-.5,1.),t,width,short,np.broadcast_to(SIDE,short.shape),
                      np.minimum(near[:,OPP],near),near[:,OPP]-near),axis=2)
    if images is not None:
        assert images.dtype==np.uint8 and images.shape==(len(row),200,200)
        scalars=np.concatenate((scalars,sparse(images,i,win,b,width)),axis=2)
    canon=np.where(landscape[:,None,None],scalars[:,[1,0,3,2]],scalars)
    mean=(canon[:,:2]+canon[:,2:])*.5
    diff=np.abs(canon[:,:2]-canon[:,2:])
    summary=np.concatenate((base,cat,mean.reshape(n,-1),diff.reshape(n,-1)),axis=1)
    x=np.concatenate((np.broadcast_to(summary[:,None],(n,4,summary.shape[1])),
                      scalars,scalars[:,OPP],.5*(scalars[:,SWAP]+scalars[:,OPP[SWAP]])),axis=2)
    return (i,j),dict(sides=x.reshape(n*4,-1).astype(np.float32),summary=summary.astype(np.float32),
                      box=b.astype(np.float32),size=width.astype(np.float32),score=p.astype(np.float32),
                      horizontal=landscape)

def quality(g,shift):
    # Symmetric summaries of both proposed shifts. At fitting time shifts come from a different fold.
    canon=np.where(g["horizontal"][:,None],shift[:,[1,0,3,2]],shift)
    a=canon[:,:2];b=canon[:,2:]
    return np.concatenate((g["summary"],a+b,np.abs(a-b),np.abs(shift).max(-1,keepdims=True)),1).astype(np.float32)

def adjust(g,shift,window):
    return priority.clip(g["box"]+SIGN*g["size"]*shift,window)

def stack(rows):
    pad=np.zeros((len(rows),K,6),np.float32)
    for i,row in enumerate(rows):pad[i,:min(K,len(row))]=row[:K]
    return pad

def corrections(rows,window,images,trees,impl=forest.predict):
    ij,g=location(stack(rows),window,images)
    if g is None:return ij,None
    u=impl(forest.read(trees,"box"),g["sides"]).astype(np.float32).reshape(-1,4).clip(-.15,.15)
    b=adjust(g,u,window)
    q=impl(forest.read(trees,"score"),quality(g,u)).clip(.002,.999).astype(np.float32)
    return ij,(b,q)

def apply(rows,window,updates,ratio,blend,move=True):
    (i,j),values=updates
    data=[a.copy() for a in rows]
    if values is not None:
        b,q=values
        p=np.array([rows[z][w,4] for z,w in zip(i,j,strict=True)])
        t=np.clip((p-MIN)/.042,0.,1.)*blend
        s=(p**(1.-t))*(q**t) if blend else p
        for k,(z,w) in enumerate(zip(i,j,strict=True)):
            if move:data[z][w,:4]=b[k]
            data[z][w,4]=s[k]
    return [priority.process(a,window,ratio) for a in data]

def infer(rows,window,images,trees,ratio,blend,impl=forest.predict):
    return apply(rows,window,corrections(rows,window,images,trees,impl),ratio,blend)
