"""A single-frame, serialized inference runner and an ordinary PyTorch batch reference."""
from pathlib import Path
import hashlib,json,math,os
os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",YOLO_VERBOSE="false")
os.environ.setdefault("YOLO_CONFIG_DIR",str(Path(__file__).resolve().parents[2]/"runs/.ultralytics"))
import cv2
import numpy as np
import torch,torchvision
from ultralytics.utils.nms import non_max_suppression
from models.peer.network import new_model
from models.regression import SpanProjection
from models.contour import forest
from . import native, edges

SHAPES={"neu":((200,200),(672,672),(16,16,656,656)),
        "gc10":((1000,2048),(352,672),(16,19,656,332))}
RECIPE=dict(method="geometry",weight=.5,ratio=2,min_score=.008,limit=24)
MODES=("fp32","nhwc","mixed")
def digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def metadata(bundle):
    path=Path(bundle)
    a=json.loads((path/"manifest.json").read_text("utf8"))
    if a["format"]!=2 or a["dataset"] not in SHAPES or a["config"]!=RECIPE:
        raise ValueError("Unsupported numerical bundle")
    if len(a["names"])!={"neu":6,"gc10":10}[a["dataset"]]:raise ValueError("Incompatible class list")
    if a["files"]!={name:digest(path/name) for name in ("detector.npz","trees.npz")}:
        raise ValueError("Weight or calibration checksum mismatch")
    return a

def network(path,ds,names,device):
    m=new_model(len(names),True)
    head=m.model[-1]
    head.dfl=SpanProjection(head.dfl,"span")
    with np.load(path,allow_pickle=False) as f:
        m.load_state_dict({k:torch.from_numpy(v) for k,v in f.items()},strict=True)
    m.names=dict(enumerate(names))
    for module in m.modules():
        if hasattr(module,"inplace"):module.inplace=True
    return m.float().eval().to(device).fuse(verbose=False).requires_grad_(False)

def parameters(bundle):
    with np.load(Path(bundle)/"trees.npz",allow_pickle=False) as f:t=dict(f)
    for key,dim in [("box",85),("score",66)]:
        tree=forest.read(t,key)
        forest.validate(tree)
        if tree["dim"][0]!=dim:raise ValueError("Invalid tree inputs")
    return t

def windowed(im,ds):
    shape,canvas,(l,t,r,b)=SHAPES[ds]
    if not isinstance(im,np.ndarray) or im.dtype!=np.uint8 or im.shape!=(*shape,3):
        raise ValueError(f"Expected a uint8 BGR image of shape {(*shape,3)}")
    x=np.full((*canvas,3),114,np.uint8)
    cv2.resize(im,(r-l,b-t),dst=x[t:b,l:r],interpolation=cv2.INTER_LINEAR)
    return x

def tensor(images,ds,device):
    a=np.stack([windowed(im,ds) for im in images])
    return torch.from_numpy(a[:,:,:,::-1].copy()).permute(0,3,1,2).contiguous().to(device).float().div_(255.)

def original(a,ds,threshold):
    if not math.isfinite(threshold) or not .001<=threshold<=1.:raise ValueError("threshold must lie in [0.001,1]")
    (h,w),_,(l,t,r,b)=SHAPES[ds]
    v=a[a[:,4]>=threshold].copy()
    v[:,:4]=(v[:,:4]-[l,t,l,t])*[w/(r-l),h/(b-t),w/(r-l),h/(b-t)]
    v[:,:4]=np.clip(v[:,:4],0,[w,h,w,h])
    return v[(v[:,2]>v[:,0])&(v[:,3]>v[:,1])]

def reference(raw):
    return [t.cpu().numpy() for t in non_max_suppression(raw,.001,.70,multi_label=True,max_det=300)]

class Decoded:
    """Input and output stay FP32. Mixed precision is opt-in and keeps the integral and decode FP32."""
    def __init__(self,model,mode):
        if mode not in MODES:raise ValueError(mode)
        self.net=model.eval().requires_grad_(False)
        self.mode=mode
        if mode=="mixed":
            if not next(model.parameters()).is_cuda:raise ValueError("Mixed backend requires CUDA")
            self.net.half()
            head=model.model[-1]
            head.dfl.float()
            decode=head._inference
            def float_decode(x):
                f=dict(x,boxes=x["boxes"].float(),scores=x["scores"].float())
                return decode(f)
            head._inference=float_decode
            head.shape=None
        if mode!="fp32": self.net.to(memory_format=torch.channels_last)

    def __call__(self,x):
        if self.mode=="mixed": x=x.to(dtype=torch.float16,memory_format=torch.channels_last)
        elif self.mode=="nhwc": x=x.contiguous(memory_format=torch.channels_last)
        return self.net(x)[0].float().contiguous()

class Runner:
    """Batch size one. Buffers belong to this instance; do not call from two threads concurrently."""
    @torch.inference_mode()
    def __init__(self,model,ds,trees=None,mode="fp32",graph=True,use_native=True):
        self.ds=ds
        self.window=SHAPES[ds][2]
        self.trees=trees
        self.device=next(model.parameters()).device
        self.mode=mode
        self.nc=model.model[-1].nc
        self.kernel=native.Kernel(trees) if use_native else None
        self.compute=Decoded(model,mode)
        self.shape=(1,3,*SHAPES[ds][1])
        self.graph=None
        self.gpu=self.device.type=="cuda"
        self.inp=torch.zeros(self.shape,dtype=torch.float32,device=self.device)
        if graph and self.gpu:
            with torch.cuda.device(self.device):
                s=torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(5): self.compute(self.inp)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize(self.device)
                self.graph=torch.cuda.CUDAGraph()
                self.anchors=(model.model[-1].anchors,model.model[-1].strides)
                with torch.cuda.graph(self.graph,stream=s):self.out=self.compute(self.inp)
                torch.cuda.synchronize(self.device)
        h,w=self.shape[-2:]
        self.host=torch.empty((self.nc+4,21*(h//32)*(w//32)),dtype=torch.float32,pin_memory=self.gpu)
        self.rgb=torch.full((h,w,3),114,dtype=torch.uint8,pin_memory=self.gpu)
        self.rgb_np=self.rgb.numpy()
        self.frame=torch.empty((h,w,3),dtype=torch.uint8,device=self.device)
        self.order=torch.tensor([2,1,0],device=self.device)
        self._graph_preprocess()

    @torch.inference_mode()
    def _prepare(self):
        return self.frame.index_select(2,self.order).permute(2,0,1).contiguous().unsqueeze(0).float().div_(255.)

    @torch.inference_mode()
    def _graph_preprocess(self):
        self.preprocess=None
        if self.graph is not None:
            with torch.cuda.device(self.device):
                self.frame.copy_(self.rgb)
                stream=torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):self._prepare()
                torch.cuda.synchronize(self.device)
                self.preprocess=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.preprocess,stream=stream):self.prepared=self._prepare()
                torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def tensor(self,image):
        if not isinstance(image,np.ndarray) or image.shape!=(*SHAPES[self.ds][0],3) or image.dtype!=np.uint8:
            raise ValueError(f"Expected a uint8 BGR image of shape {(*SHAPES[self.ds][0],3)}")
        l,t,r,b=self.window
        cv2.resize(image,(r-l,b-t),dst=self.rgb_np[t:b,l:r],interpolation=cv2.INTER_LINEAR)
        if not self.gpu:
            return torch.from_numpy(self.rgb_np[:,:,::-1].copy()).permute(2,0,1).contiguous().unsqueeze(0).float().div_(255.)
        self.frame.copy_(self.rgb,non_blocking=True)
        if self.preprocess is None:return self._prepare()
        self.preprocess.replay()
        return self.prepared

    @torch.inference_mode()
    def decode(self,x):
        if x.shape!=self.shape or x.device!=self.device or x.dtype!=torch.float32:
            raise ValueError("Input shape, device or precision mismatch")
        if self.graph is None:return self.compute(x)
        self.inp.copy_(x)
        self.graph.replay()
        return self.out

    @torch.inference_mode()
    def forward(self,x):
        raw=self.decode(x)
        if self.kernel is None:
            a=reference(raw)
            if self.trees is None:return a[0]
            return edges.infer(a,self.window,None,self.trees,RECIPE["ratio"],RECIPE["weight"])[0]
        if self.gpu:
            self.host.copy_(raw[0],non_blocking=True)
            torch.cuda.current_stream(self.device).synchronize()
            arr=self.host.numpy()
        else:arr=raw[0].numpy()
        a=self.kernel.nms(arr)
        if self.trees is None:return a
        return self.kernel.process(a,self.window,RECIPE["ratio"],RECIPE["weight"])

    def predict(self,image,threshold=.25):
        return original(self.forward(self.tensor(image)),self.ds,threshold)

class Detector(Runner):
    def __init__(self,bundle,device="cpu",mode="fp32",graph=True,use_native=None):
        self.meta=metadata(bundle)
        ds=self.meta["dataset"]
        self.names=self.meta["names"]
        m=network(Path(bundle)/"detector.npz",ds,self.names,device)
        if use_native is None:use_native=(native.dest()/"build.json").is_file()
        super().__init__(m,ds,parameters(bundle),mode,graph,use_native)
