"""Portable numerical tree inputs with an optional C++ implementation for batch one."""
from pathlib import Path
import ctypes as ct
import hashlib
import sys
import json
import os
import numpy as np
from models.contour import forest
from . import edges as E
from . import priority as P

SOURCE=Path(__file__).with_name("fast.cpp")
LIB="steel.dll" if sys.platform=="win32" else "libsteel.so"
FLAGS=("-std=c++17","-O3","-ffp-contract=off","-fno-fast-math","-fno-math-errno","-shared")
FLAGS+=("-static","-static-libgcc","-static-libstdc++") if sys.platform=="win32" else ("-fPIC",)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dest():
    tag=hashlib.sha256((sha(SOURCE)+" ".join(FLAGS)+sys.platform).encode()).hexdigest()
    return Path(__file__).resolve().parents[2]/"runs"/"steel_v2"/"kernels"/tag[:20]

def f32(a):
    return np.ascontiguousarray(a,dtype=np.float32)

class Forest(ct.Structure):
    _fields_=[("roots",ct.c_void_p),("nodes",ct.c_void_p),("values",ct.c_void_p),
              ("count",ct.c_int),("n",ct.c_int),("dim",ct.c_int),("bias",ct.c_double)]
    def __init__(self,spec):
        forest.validate(spec)
        self.mem=(np.ascontiguousarray(spec["roots"],np.int32),
                  np.ascontiguousarray(np.column_stack([spec[k] for k in ("feature","left","right")]),np.int32),
                  np.ascontiguousarray(np.column_stack([spec[k] for k in ("threshold","value")]),np.float64))
        super().__init__(*[v.ctypes.data for v in self.mem],len(self.mem[0]),len(self.mem[1]),int(spec["dim"][0]),float(spec["baseline"][0]))

class Kernel:
    def __init__(self,trees=None,photo=False):
        folder=dest()
        receipt=json.loads((folder/"build.json").read_text("utf8"))
        lib=folder/LIB
        if receipt["file"]!=sha(lib) or lib.resolve()!=lib or receipt["source"]!=sha(SOURCE) or receipt["flags"]!=list(FLAGS):
            raise RuntimeError("The local build does not match the source")
        self.photo=photo
        self.dll=ct.CDLL(str(lib))
        i=ct.c_int;v=ct.c_void_p;t=ct.POINTER(Forest)
        self.dll.suppress.argtypes=[v,i,i,v,v]
        self.dll.suppress.restype=i
        self.dll.estimate.argtypes=[v,i,v,v,t,t,v]
        self.dll.estimate.restype=i
        if trees is not None:
            self.position=Forest(forest.read(trees,"box"))
            self.quality=Forest(forest.read(trees,"score"))

    def nms(self,raw,ids=False):
        a=f32(raw)
        if a.ndim!=2 or not 6<=a.shape[0]<=14 or not 1<=a.shape[1]<=100000:
            raise ValueError("Expected decoded outputs in [4+classes,anchors] layout")
        data=np.empty((300,6),np.float32)
        indices=np.empty(300,np.int32)
        n=self.dll.suppress(a.ctypes.data,a.shape[0]-4,a.shape[1],data.ctypes.data,indices.ctypes.data)
        if n<0:raise ValueError("Detector produced invalid data",n)
        return (data[:n],indices[:n]) if ids else data[:n]

    def updates(self,rows,window,image=None):
        a=f32(rows)
        w=f32(window)
        if w.shape!=(4,) or a.ndim!=2 or a.shape[1]!=6 or len(a)>300:
            raise ValueError("Expected N x 6 and a valid window")
        if self.photo:
            if image is None or image.dtype!=np.uint8 or image.shape!=(200,200):raise ValueError("Missing thumbnail")
            image=np.ascontiguousarray(image)
        else:image=None
        shifts=np.empty((E.K,5),np.float32)
        n=self.dll.estimate(a.ctypes.data,min(len(a),E.K),w.ctypes.data,None if image is None else image.ctypes.data,
                   ct.byref(self.position),ct.byref(self.quality),shifts.ctypes.data)
        if n<0:raise ValueError("Incompatible features or model",n)
        return shifts[:n]

    def process(self,rows,window,ratio,blend,image=None):
        if not len(rows):return rows.copy()
        result=self.updates(rows,window,image)
        n=len(result)
        b=rows[:,:4].copy()
        s=rows[:,4].copy()
        if n:
            hw=np.maximum(b[:n,2:]-b[:n,:2],1.)
            b[:n]+=E.SIGN*np.tile(hw,2)*result[:,:4]
            p=s[:n]
            t=np.clip((p-E.MIN)/.042,0.,1.)*blend
            s[:n]=p**(1.-t)*(result[:,4]**t)
        b=P.clip(b,window)
        if ratio!=1:
            s=P.risk(s,P.weight(P.aspect(b)),ratio)
        return P.reorder(rows,b,s)
