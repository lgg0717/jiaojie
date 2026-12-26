"""Training and inference share the post-NMS measurement and all coordinate conventions."""
import numpy as np
import torch
from models.contour import axis,forest,readout,features
from models.steel_v2 import edges as E, priority as P
from models.contour_fast.native import Kernel

def batch_profile(x,win,im,kernel):
    b=len(x)
    mask=x[:,:,4]>=E.MIN
    w=np.tile(np.asarray(win,np.int32),(b,1))
    boxes=x[:,:,:4]
    obs=dict(native=np.zeros((b,300,6),np.float32),window=w,image=im,count=np.zeros(b,np.int32))
    obs["native"][:,:E.K]=x
    if kernel is not None:return kernel.profiles(obs,mask)
    orient=boxes[:,:,2]-boxes[:,:,0]>boxes[:,:,3]-boxes[:,:,1]
    return features.profiles(obs,dict(box=boxes,flip=orient))[0][mask]

@torch.inference_mode()
def measure(x,win,im,net,kernel):
    m=x[:,:,4]>=E.MIN
    b=x[m][:,:4].copy()
    if len(b)==0:return np.empty((0,4,4),np.float32)
    p=batch_profile(x,win,im,kernel)
    flip=b[:,2]-b[:,0]>b[:,3]-b[:,1]
    w=np.tile(np.asarray(win,np.float32),(len(b),1))
    data=axis.inputs(*map(torch.from_numpy,(p,b,w,flip)))
    a,u=net(*data)
    shift=features.take_axis(a.numpy(),flip)
    std=features.take_axis(u.numpy(),flip)
    return indicators(shift,std)

def indicators(shift,std):
    return np.stack([shift,std,np.abs(shift)/(.01+std),shift/(1+(std/.08)**2)],-1).astype(np.float32)

def enrich(g,z):
    sign=np.where(g["horizontal"][:,None,None],z[:,[1,0,3,2]],z)
    summary=np.concatenate((sign[:,:2]+sign[:,2:],np.abs(sign[:,:2]-sign[:,2:])),1).reshape(len(z),16)
    pair=np.concatenate([z,z[:,E.OPP],np.broadcast_to(summary[:,None],(len(z),4,16))],2)
    return dict(g,sides=np.column_stack((g["sides"],pair.reshape(-1,24))),
                summary=np.column_stack((g["summary"],summary)))

def update(rows,win,im,net,trees,kernel=None):
    assert 0<len(rows)<=8
    x=E.stack(rows)
    ij,g=E.location(x,win)
    if g is None:return ij,None
    h=enrich(g,measure(x,win,im,net,kernel))
    predict=forest.predict if kernel is None else kernel.predict
    u=predict(forest.read(trees,"box"),h["sides"]).astype(np.float32).reshape(-1,4).clip(-.15,.15)
    q=predict(forest.read(trees,"score"),E.quality(h,u)).clip(.002,.999).astype(np.float32)
    return ij,(E.adjust(h,u,win),q)

def arms(rows,win,t,ratio,blend):
    return dict(unified=E.apply(rows,win,t,ratio,blend),neutral=E.apply(rows,win,t,1,blend),
                position=E.apply(rows,win,t,1,0.),rank=E.apply(rows,win,t,ratio,blend,move=False))
