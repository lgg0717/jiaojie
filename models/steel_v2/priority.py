"""Prioritise high aspect-ratio candidates under an explicit miss cost. No training labels at inference."""
import numpy as np

def clip(box,window):
    left,top,right,bottom=window
    b=box.copy()
    b[...,0::2]=b[...,0::2].clip(left,right)
    b[...,1::2]=b[...,1::2].clip(top,bottom)
    return np.where((b[...,2:]-b[...,:2]>1).all(-1,keepdims=True),b,box)

def aspect(b):
    wh=np.maximum(b[...,2:]-b[...,:2],1.)
    return wh.max(-1)/wh.min(-1)

def weight(ar,power=6):
    # Continuous fraction, half the maximum extra miss cost at aspect four.
    u=(4./np.maximum(ar,1.))**power
    return 1./(1.+u)

def risk(score,prob,ratio):
    # Multiply odds; score is a ranking utility and cannot be interpreted as hit probability.
    add=prob*(ratio-1.)
    return (score*(1.+add)/(1.+score*add)).clip(0.,1.)

def reorder(rows,boxes,score):
    b=np.column_stack((boxes,score,rows[:,5])).astype(np.float32)
    b=b[b[:,4]>.001]
    return b[np.argsort(-b[:,4],kind="stable")]

def process(rows,window,ratio,power=6,clip_output=True):
    if not len(rows):return rows.copy()
    b=clip(rows[:,:4],window)
    p=weight(aspect(b),power)
    s=risk(rows[:,4],p,ratio) if ratio!=1 else rows[:,4]
    return reorder(rows,b if clip_output else rows[:,:4],s)
