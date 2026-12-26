"""Checked local FP32 kernels. No toolchain needed for the reference runtime."""
from pathlib import Path
import ctypes as C
import hashlib
import json
import sys
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[2]
CPP=Path(__file__).with_name("scan.cpp")
BASE=ROOT/"runs/contour_cpu"
LIB="readout.dll" if sys.platform=="win32" else "libreadout.so"
FLAGS=("-std=c++17","-O3","-fno-math-errno","-fno-fast-math","-ffp-contract=off","-shared")
LINK=("-static","-static-libgcc","-static-libstdc++") if sys.platform=="win32" else ("-fPIC",)
GRID=np.stack([np.linspace(-.9,.9,37,dtype=np.float32)+.5,
               np.linspace(-.75,.75,37,dtype=np.float32)+.5,
               np.linspace(0.,1.,37,dtype=np.float32)])


def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def dest():
    sig=hashlib.sha256((sha(CPP)+" ".join(FLAGS+LINK)+sys.platform).encode()).hexdigest()
    return BASE/sig[:20]


def files():
    d=dest()
    receipt=json.loads((d/"build.json").read_text("utf8"))
    if (receipt["source"]!=sha(CPP) or receipt["flags"]!=list(FLAGS+LINK) or
        receipt["file"]!=sha(d/LIB) or (d/LIB).resolve()!=d/LIB):
        raise RuntimeError("Rebuild the local kernel from the current sources")
    return d/LIB


def ptr(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))


class Kernel:
    def __init__(self):
        dll=C.CDLL(str(files()))
        f32=ptr(np.float32); f64=ptr(np.float64); i32=ptr(np.int32)
        i=C.c_int
        dll.profile_grid.argtypes=[i32,f32,i,f32,f32,f32]
        dll.profile_grid.restype=i
        dll.profile_rows.argtypes=[f32,f32,i,f32,f32]
        dll.profile_rows.restype=i
        dll.tree_rows.argtypes=[f32,i,i,i32,i,i32,i32,i32,f64,f64,i,C.c_double,f64]
        dll.tree_rows.restype=i
        self.dll=dll

    def profiles(self,obs,mask):
        n=len(obs["count"])
        if mask.shape!=(n,24) or mask.dtype!=np.bool_ or not 1<=n<=8: raise ValueError("Invalid mask")
        im=np.ascontiguousarray(obs["image"])
        win=np.ascontiguousarray(obs["window"])
        if im.shape!=(n,200,200) or win.shape!=(n,4) or obs["native"].shape!=(n,300,6): raise ValueError("Invalid proposal batch")
        boxes=np.ascontiguousarray(obs["native"][:,:24,:4][mask])
        total=len(boxes)
        xy=np.empty((total,37,37,2),np.float32)
        valid=np.empty((total,37,37),np.float32)
        pixel=np.empty_like(valid)
        offset=0
        for i,num in enumerate(mask.sum(1).tolist()):
            if not num: continue
            take=slice(offset,offset+num)
            if self.dll.profile_grid(win[i],boxes[take],num,GRID,xy[take],valid[take]): raise ValueError("Invalid box")
            cv2.remap(im[i].astype(np.float32),xy[take].reshape(-1,37,2),None,interpolation=cv2.INTER_LINEAR,
                      dst=pixel[take].reshape(-1,37),borderMode=cv2.BORDER_REPLICATE)
            offset+=num
        if offset!=total: raise ValueError("Invalid mapping")
        result=np.empty((total,2,37,8),np.float32)
        rc=self.dll.profile_rows(pixel,valid,total,GRID,result)
        if rc: raise ValueError("Invalid profile input",rc)
        return result

    def predict(self,tree,x):
        if x.ndim!=2 or x.shape[1]!=tree["dim"][0] or x.shape[0]>8*24*4: raise ValueError("Invalid features")
        n=len(tree["feature"])
        if n>10000 or tree["roots"].ndim!=1 or len(tree["roots"])>100: raise ValueError("Invalid trees")
        if any(tree[k].shape!=(n,) for k in ("feature","left","right","threshold","value")): raise ValueError("Invalid tree layout")
        result=np.empty(len(x),np.float64)
        rc=self.dll.tree_rows(np.ascontiguousarray(x),len(x),x.shape[1],tree["roots"],len(tree["roots"]),
            tree["feature"],tree["left"],tree["right"],tree["threshold"],tree["value"],n,float(tree["baseline"][0]),result)
        if rc: raise ValueError("Invalid regression tree",rc)
        return result
