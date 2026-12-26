"""Single-pass detector and frozen numerical calibration. The inference API accepts uint8 images, never labels."""
from pathlib import Path
import hashlib
import json
import os
import math

os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false")
os.environ.setdefault("YOLO_CONFIG_DIR",str(Path(__file__).resolve().parents[1]/"runs/.ultralytics"))
import cv2
import numpy as np
import torch
import torchvision  # Use the identical torchvision NMS backend as the recorded validator.
from models.peer.network import new_model
from models.regression import SpanProjection
from models.contour import readout

FILES=("detector.npz","axis.npz","trees.npz")
SPEC=dict(family="fusion",kind="aligned",stage="both",weight=.75)
SHAPES={"neu":((200,200),(672,672),(16,16,656,656)),
        "gc10":((1000,2048),(352,672),(16,19,656,332))}


def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def preprocess(bgr,ds):
    """Native linear long-side resize, then the fixed development rectangle. No box information."""
    size,shape,win=SHAPES[ds]
    if not isinstance(bgr,np.ndarray) or bgr.dtype!=np.uint8 or bgr.shape!=(*size,3):
        raise ValueError(f"Expected uint8 BGR {size[0]} x {size[1]} for {ds}")
    x,y,r,b=win
    canvas=np.full((*shape,3),114,np.uint8)
    canvas[y:b,x:r]=cv2.resize(bgr,(r-x,b-y),interpolation=cv2.INTER_LINEAR)[:,:,::-1]
    return canvas


def original_xyxy(rows,ds,clip=True):
    """Projection for display only. AP always uses unmodified detector-space outputs."""
    (h,w),_,(l,t,r,b)=SHAPES[ds]
    a=np.asarray(rows,dtype=np.float32).reshape(-1,6).copy()
    a[:,:4]=(a[:,:4]-[l,t,l,t])*[w/(r-l),h/(b-t),w/(r-l),h/(b-t)]
    if clip: a[:,:4]=np.clip(a[:,:4],0,[w,h,w,h])
    return a


def check(bundle):
    meta=json.loads((bundle/"manifest.json").read_text("utf-8"))
    if meta["format"]!=1 or meta["dataset"] not in SHAPES or meta["readout"]!=SPEC:
        raise ValueError("Unknown detector bundle")
    if len(meta["names"])!={"neu":6,"gc10":10}[meta["dataset"]]:
        raise ValueError("Class count mismatch")
    if meta["files"]!={q:sha(bundle/q) for q in FILES}:
        raise ValueError("Model file digest mismatch")
    return meta


class Detector:
    def __init__(self,bundle,device="cpu"):
        folder=Path(bundle)
        self.meta=check(folder)
        self.ds=self.meta["dataset"]
        self.names=self.meta["names"]
        self.device=torch.device(device)
        self.window=SHAPES[self.ds][-1]
        m=new_model(len(self.names),True)
        head=m.model[-1]
        head.dfl=SpanProjection(head.dfl,"span")
        with np.load(folder/"detector.npz",allow_pickle=False) as f:
            m.load_state_dict({k:torch.from_numpy(x) for k,x in f.items()},strict=True)
        m.names=dict(enumerate(self.names))
        for module in m.modules():
            if hasattr(module,"inplace"): module.inplace=True
        self.detector=m.float().eval().to(self.device).fuse(verbose=False).requires_grad_(False)
        self.axis=readout.load_axis(folder/"axis.npz").requires_grad_(False)
        self.trees=readout.load_trees(folder/"trees.npz")

    def tensor(self,images):
        if not 1<=len(images)<=8: raise ValueError("Use 1 to 8 images per batch")
        rgb=np.stack([preprocess(im,self.ds) for im in images])
        return torch.from_numpy(rgb).permute(0,3,1,2).contiguous().to(self.device).float().div_(255.)

    @torch.inference_mode()
    def forward(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(3,*SHAPES[self.ds][1]) or x.dtype!=torch.float32:
            raise ValueError("Unexpected preprocessed image tensor")
        return readout.forward(x,self.detector,self.window,SPEC,self.axis,self.trees)

    def predict(self,images,threshold=.001):
        """List of N x 6 arrays. Columns are clipped original x0, y0, x1, y1, calibrated score, class."""
        if not math.isfinite(threshold) or not .001<=threshold<=1.: raise ValueError("threshold must be in [0.001, 1]")
        outputs=[]
        for a in self.forward(self.tensor(images)):
            b=original_xyxy(a[a[:,4]>=threshold],self.ds)
            outputs.append(b[(b[:,2]>b[:,0]) & (b[:,3]>b[:,1])])
        return outputs
