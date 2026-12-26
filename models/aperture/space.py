"""Pixel-centre aperture bases. Coordinates and images are in the same pixel space."""
import numpy as np

def frame(boxes,n):
    t=np.arange(n,dtype=np.float64)+.5
    cols=[[],[]]
    for x,y,w,h in np.asarray(boxes,dtype=float).reshape(-1,4):
        if min(w,h)<=0 or max(w,h)<4*min(w,h):continue
        a=int(h>w)
        loc,d=(y,h) if a else (x,w)
        u=(t-loc)/d+.5
        v=np.where((0<u)&(u<1),np.sin(np.pi*u)**2,0.)
        if v.max()>0:cols[a].append(v/v.sum())
    return tuple(np.stack(axis).T if axis else np.zeros((n,0)) for axis in cols)

def basis(h):
    if h.shape[1]==0:return h
    q,e,_=np.linalg.svd(h,full_matrices=False)
    return q[:,e>1e-10*e[0]]

def project(d,x,y):
    # d, x and y are float64 in the reference. No large projection matrices.
    z=d-(d@x)@x.T
    z-=y@(y.T@z)
    k=(1.-y@y.sum(0))[:,None]*(1.-x@x.sum(0))[None,:]
    den=(k*k).sum()
    if den>1e-14:z-=k*(z.sum()/den)
    return z

def reference(d,x,y):
    a=project(d,x,y)
    b=project(d,y,x)
    c=d-d.mean()
    rn=np.array([float(np.sqrt(np.mean(g*g))) for g in (a,b,c)])
    return np.stack([g*(min(rn)/max(float(k),1.e-14))for g,k in zip((a,b,c),rn)]),rn
