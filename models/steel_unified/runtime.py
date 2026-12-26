"""End-to-end detector for one BGR image. No dataset or label dependence."""
from pathlib import Path
import json
import numpy as np
import torch
from models.steel_v2 import runtime as V
from . import read as U, native as N

CONFIG={"ratio":4,"blend":.5}
FILES=("axis.npz","detector.npz","trees.npz")

def miniature(x,window):
    l,t,r,b=window
    z=torch.nn.functional.interpolate(x[:,0:1,t:b,l:r],size=(200,200),mode="bilinear",align_corners=False)
    return z[:,0].mul(255.).round().byte()

class Detector(V.Runner):
    """Calls on a single instance must be serialized. Coordinates are float32 xyxy, score, class index."""
    def __init__(self,bundle,device="cpu",mode="fp32",graph=True,accelerated=False):
        folder=Path(bundle)
        self.meta=json.loads((folder/"manifest.json").read_text("utf8"))
        if self.meta["format"]!="unified-1" or self.meta["config"]!=CONFIG:
            raise ValueError("Wrong model or calibration recipe")
        if self.meta["files"]!={f:V.digest(folder/f) for f in FILES}:raise ValueError("Bundle integrity failure")
        ds=self.meta["dataset"]
        self.names=self.meta["names"]
        if ds not in V.SHAPES or len(self.names)!={"neu":6,"gc10":10}[ds]:raise ValueError("Invalid channel count")
        model=V.network(folder/"detector.npz",ds,self.names,device)
        self.prior=U.readout.load_axis(folder/"axis.npz")
        data=U.readout.load_trees(folder/"trees.npz")
        if data["box_dim"][0]!=109 or data["score_dim"][0]!=82:raise ValueError("Unrecognized forest")
        if mode.startswith("spatial_"):
            from models.steel_v2 import spatial
            spatial.install(model)
            mode=mode[8:]
            if mode not in ("nhwc","mixed"):raise ValueError("Spatial kernels expect channels-last tensors")
        captured=graph and next(model.parameters()).is_cuda
        if captured:
            def copy_view(_m,_args):
                self.small=miniature(self.inp,self.window)
            hook=model.register_forward_pre_hook(copy_view)
        try:
            super().__init__(model,ds,data,mode,graph,False)
        finally:
            if captured:hook.remove()
        self.tiny=torch.empty((200,200),dtype=torch.uint8,pin_memory=self.gpu)
        self.fast=N.Kernel(self.prior,self.trees) if accelerated else None

    @torch.inference_mode()
    def forward(self,x):
        decoded=self.decode(x)
        small=self.small if self.graph is not None else miniature(x,self.window)
        if self.fast is None:
            rows=V.reference(decoded)
            t=U.update(rows,self.window,small.cpu().numpy(),self.prior,self.trees)
            return U.E.apply(rows,self.window,t,**CONFIG)[0]
        self.host.copy_(decoded[0],non_blocking=self.gpu)
        self.tiny.copy_(small[0],non_blocking=self.gpu)
        if self.gpu:torch.cuda.current_stream(self.device).synchronize()
        rows=self.fast.nms(self.host.numpy())
        z=self.fast.features(rows,self.window,self.tiny.numpy())
        return self.fast.apply(rows,self.window,z,**CONFIG)
