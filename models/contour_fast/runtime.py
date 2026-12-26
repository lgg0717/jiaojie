"""Optional low-overhead implementation of the fixed readout and static CUDA detector replay."""
from models.contour_runtime import Detector,SHAPES,torch,np
from models.contour import features as features,tabular as tab,axis,forest,fusion,readout
from models.contour.evidence import collect
from .native import Kernel


class Readout:
    def __init__(self,model,trees):
        self.model=model
        self.kernel=Kernel()
        self.position=forest.read(trees,"box")
        self.quality=forest.read(trees,"score")
        for spec in (self.position,self.quality): forest.validate(spec)

    @torch.inference_mode()
    def infer(self,obs):
        if not 1<=len(obs["count"])<=8: raise ValueError("Use 1 to 8 frames")
        g=features.describe(obs)
        mask=g["score"]>=.01
        shift=np.zeros_like(g["box"])
        q=g["score"].copy()
        if mask.any():
            # No tree consumes the full photo summary. Only the original 2 x 37 x 8 input
            # to the small estimator is needed, and only for candidates above the gate.
            prof=self.kernel.profiles(obs,mask)
            flip=g["flip"][mask]
            args=axis.inputs(*(torch.from_numpy(v) for v in (prof,g["box"][mask],g["window"][mask],flip)))
            a,b=self.model(*args)
            d=np.zeros_like(shift); sigma=np.full_like(shift,.1)
            d[mask]=features.take_axis(a.numpy(),flip)
            sigma[mask]=features.take_axis(b.numpy(),flip)
            g["profiles"]=g["photo"]=g["score"]
            z=fusion.side_matrix(g,d,sigma,mask)
            offsets=self.kernel.predict(self.position,z).reshape(-1,4)
            shift[mask]=features.take_axis(np.clip(offsets,-.15,.15),flip)
            t=fusion.quality_matrix(g,d,sigma,mask,shift)
            q[mask]=self.kernel.predict(self.quality,t).clip(.002,.999)
        return features.apply_rows(readout.raw(obs),tab.adjust(g,shift),tab.blend(g,q,.75))

    def forward(self,x,y,window):
        obs,_=collect(x,y,window)
        return self.infer({k:v.cpu().numpy() for k,v in obs.items()})


class StaticDetector:
    """Single stream, serialized calls only. Prediction tensors are reused by the next replay."""
    @torch.inference_mode()
    def __init__(self,network,example):
        if not example.is_cuda or network.training or example.dtype!=torch.float32:
            raise ValueError("CUDA FP32 eval model expected")
        self.network=network
        self.x=example.clone()
        self.device=self.x.device
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.device(self.device):
            stream=torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4): network(self.x)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            # A later eager tail batch can replace the head's cached anchors.
            # Keep the captured storage alive for the lifetime of this graph.
            head=network.model[-1]
            self.anchors=(head.anchors,head.strides)
            with torch.cuda.graph(self.graph,stream=stream):
                self.output=network(self.x)
            torch.cuda.synchronize()

    @torch.inference_mode()
    def __call__(self,x):
        if x.device!=self.device or x.shape!=self.x.shape or x.dtype!=self.x.dtype:
            raise ValueError("Graph input differs from warmup settings")
        self.x.copy_(x)
        self.graph.replay()
        return self.output


class FastDetector(Detector):
    """Same package and contract as Detector. Graph capture is opt-in, with eager fallback for a tail batch."""
    def __init__(self,bundle,device="cpu",graph_batch=None):
        super().__init__(bundle,device)
        self.fast=Readout(self.axis,self.trees)
        self.replay=None
        if graph_batch is not None:
            if graph_batch not in range(1,9) or self.device.type!="cuda":
                raise ValueError("Graph replay needs CUDA and a fixed batch from 1 to 8")
            shape=(graph_batch,3,*SHAPES[self.ds][1])
            self.replay=StaticDetector(self.detector,torch.zeros(shape,device=self.device,dtype=torch.float32))

    @torch.inference_mode()
    def forward(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(3,*SHAPES[self.ds][1]) or x.dtype!=torch.float32 or not 1<=len(x)<=8:
            raise ValueError("Unexpected input")
        run=self.replay if self.replay is not None and self.replay.x.shape==x.shape else self.detector
        return self.fast.forward(x,run(x),self.window)
