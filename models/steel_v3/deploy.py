"""Inference-only numerical checkpoints and single-image execution for hardware replication."""
from __future__ import annotations
import os
os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",YOLO_VERBOSE="false")
from pathlib import Path
import json,math,hashlib,ctypes as ct
import cv2,numpy as np
import torch,torchvision
from models.peer.network import new_model
from models.steel_v2 import runtime as V,native as N
from models.steel_unified import runtime as U,native as UN


ROOT=Path(__file__).resolve().parents[2]
BUNDLES=ROOT/"runs/steel_v3/devices"
if not BUNDLES.exists() and (ROOT/"bundles").exists():
    BUNDLES=ROOT/"bundles"
CONFIGS=dict(neu=((200,200),(672,672),(16,16,656,656),(0,0,640,640)),
             gc10=((1000,2048),(352,672),(16,19,656,332),(0,163,640,476)))

def settings(ds,shape):
    a,b,c,d=CONFIGS[ds]
    if shape=="square":return a,(640,640),d
    if shape=="original":return a,b,c
    raise ValueError(shape)
def digest(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def archive(folder):
    m=json.loads((folder/"manifest.json").read_text("utf8"))
    assert m["format"]=="device-1" and m["dataset"] in CONFIGS
    for name,h in m["weights"].items():
        if Path(name).name!=name or digest(folder/name)!=h:raise ValueError(f"Wrong file {name}")
    return m

def load_numeric(path,net):
    with np.load(path,allow_pickle=False) as z:
        for q in z.files:
            if not np.isfinite(z[q]).all():raise ValueError(f"Nonfinite parameter {q}")
        net.load_state_dict({k:torch.as_tensor(z[k]) for k in z.files},strict=True)
    return net.eval().requires_grad_(False)

def base(path,names,device):
    m=load_numeric(path,new_model(len(names),False))
    m.names=dict(enumerate(names))
    for module in m.modules():
        if hasattr(module,"inplace"):module.inplace=True
    return m.float().eval().to(device).fuse(verbose=False).requires_grad_(False)

class CommonNMS:
    nms=N.Kernel.nms
    def __init__(self):
        self.dll=ct.CDLL(str(UN.checked()))
        self.dll.suppress.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.dll.suppress.restype=ct.c_int

def capture(fn,args,device):
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(4):fn(*args)
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        out=fn(*args)
    torch.cuda.synchronize(device)
    return graph,out

class Engine:
    """One instance per serialized stream. All outputs are original-pixel xyxy, score, class."""
    @torch.inference_mode()
    def __init__(self,folder,variant,device="cpu",precision="fp32",shape="original",fast=False,graph=True,spatial=False):
        self.folder=Path(folder)
        self.meta=archive(self.folder)
        self.ds=self.meta["dataset"];self.names=self.meta["names"]
        self.variant=variant
        self.precision=precision
        self.fast=bool(fast);self.spatial=bool(spatial and variant!="r0")
        if variant not in self.meta["variants"]:raise ValueError("Weights not supplied for "+str(variant))
        if precision not in ("fp32","fp16"):raise ValueError("Unknown precision")
        self.raw,self.hw,self.window=settings(self.ds,shape)
        self.gpu=torch.device(device).type=="cuda"
        if not self.gpu and (precision!="fp32" or self.spatial):raise ValueError("CPU supports native FP32 only")
        self.device=torch.device("cuda:0") if str(device)=="cuda" else torch.device(device)
        weights=self.folder
        if variant=="r0":model=base(weights/"r0.npz",self.names,self.device)
        else:model=V.network(weights/"detector.npz",self.ds,self.names,self.device)
        if self.spatial:
            from models.steel_v2.spatial import install
            install(model)
        mode="mixed" if precision=="fp16" else ("nhwc" if self.spatial else "fp32")
        self.compute=V.Decoded(model,mode)
        self.head=None;self.small=None
        if variant=="gain":
            from models.steel_v3.gain import Gain
            head=load_numeric(weights/"gain.npz",Gain(V.SHAPES[self.ds][2],V.SHAPES[self.ds][1]))
            reference=Gain(V.SHAPES[self.ds][2],V.SHAPES[self.ds][1])
            current=Gain(self.window,self.hw)
            for k,old in head.named_buffers():
                assert torch.equal(old,reference.get_buffer(k)),k
                if k in ("norm","window"):old.copy_(current.get_buffer(k))
                else:assert torch.equal(old,current.get_buffer(k)),k
            self.head=head.to(self.device).eval()
        elif variant not in ("student","unified","r0"):
            raise ValueError("Unsupported inference head")
        if variant=="unified":
            self.prior=U.U.readout.load_axis(weights/"axis.npz")
            self.trees=U.U.readout.load_trees(weights/"trees.npz")
            self.kernel=UN.Kernel(self.prior,self.trees) if fast else None
        else:self.kernel=CommonNMS() if fast else None
        self.shape=(1,3,*self.hw)
        self.inp=torch.zeros(self.shape,dtype=torch.float32,device=self.device)
        self.graph=None;self.pre=None;self.post=None
        self.rgb=torch.full((*self.hw,3),114,dtype=torch.uint8,pin_memory=self.gpu)
        self.rgb_np=self.rgb.numpy()
        self.image=torch.empty((*self.hw,3),dtype=torch.uint8,device=self.device)
        self.order=torch.tensor([2,1,0],device=self.device)
        self.host=torch.empty((4+len(self.names),21*(self.hw[0]//32)*(self.hw[1]//32)),dtype=torch.float32,pin_memory=self.gpu)
        self.tiny=torch.empty((200,200),dtype=torch.uint8,pin_memory=self.gpu)
        if graph and self.gpu:
            self.image.copy_(self.rgb)
            self.pre,self.prepared=capture(self._prepare,(),self.device)
            self.graph,self.decoded=capture(self._forward,(self.inp,),self.device)
            if variant=="unified":
                self.post,self.small=capture(U.miniature,(self.inp,self.window),self.device)
    def _prepare(self):
        return self.image.index_select(2,self.order).permute(2,0,1).contiguous().unsqueeze(0).float().div_(255.)
    def tensor(self,bgr):
        if bgr.dtype!=np.uint8 or bgr.shape!=(*self.raw,3):
            raise ValueError(f"Expected uint8 BGR of size {(*self.raw,3)}")
        l,t,r,b=self.window
        cv2.resize(bgr,(r-l,b-t),dst=self.rgb_np[t:b,l:r],interpolation=cv2.INTER_LINEAR)
        self.image.copy_(self.rgb,non_blocking=self.gpu)
        if self.pre is None:return self._prepare()
        self.pre.replay();return self.prepared
    def _forward(self,x):
        y=self.compute(x)
        return y if self.head is None else self.head(y,x)
    def forward(self,x):
        if x.shape!=self.shape or x.dtype!=torch.float32 or x.device!=self.device:raise ValueError("Input mismatch")
        if self.graph is None:return self._forward(x)
        self.inp.copy_(x)
        self.graph.replay()
        return self.decoded
    def postprocess(self,y,x):
        if self.variant=="unified":
            if self.post is None:small=U.miniature(x,self.window)
            else:
                # forward() copied this frame to inp. Always call postprocess on that frame.
                self.post.replay();small=self.small
        if self.kernel is None:
            rows=V.reference(y)
            if self.variant!="unified":return rows[0]
            z=U.U.update(rows,self.window,small.cpu().numpy(),self.prior,self.trees)
            return U.U.E.apply(rows,self.window,z,**U.CONFIG)[0]
        self.host.copy_(y[0],non_blocking=self.gpu)
        if self.variant=="unified":self.tiny.copy_(small[0],non_blocking=self.gpu)
        if self.gpu:torch.cuda.current_stream(self.device).synchronize()
        rows=self.kernel.nms(self.host.numpy())
        if self.variant!="unified":return rows
        z=self.kernel.features(rows,self.window,self.tiny.numpy())
        return self.kernel.apply(rows,self.window,z,**U.CONFIG)
    def original(self,rows,threshold):
        if not math.isfinite(threshold) or not .001<=threshold<=1:raise ValueError("threshold must lie in [.001,1]")
        h,w=self.raw;l,t,r,b=self.window
        keep=rows[rows[:,4]>=threshold].copy()
        keep[:,:4]=(keep[:,:4]-[l,t,l,t])*[w/(r-l),h/(b-t),w/(r-l),h/(b-t)]
        keep[:,:4]=np.clip(keep[:,:4],0,[w,h,w,h])
        return keep[(keep[:,2]>keep[:,0])&(keep[:,3]>keep[:,1])]
    @torch.inference_mode()
    def predict(self,bgr,threshold=.25):
        x=self.tensor(bgr)
        return self.original(self.postprocess(self.forward(x),x),threshold)
