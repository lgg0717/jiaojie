"""Optional channels-last, batch-one kernels for pre-factorized 3x3 layers. No new model weights."""
from pathlib import Path
import ctypes as ct
import sys
from functools import lru_cache
import torch
from torch import nn
from .compiler import PTR, INT, status, compile_code
from . import runtime as V

class DeviceKernels:
    def __init__(self,device):
        if device.type!="cuda":raise ValueError("CUDA device required")
        self.device=device
        with torch.cuda.device(device):
            cap=torch.cuda.get_device_capability(device)
            blob,self.info=compile_code(Path(torch.__file__).parent,10*cap[0]+cap[1])
            self.driver=ct.WinDLL("nvcuda.dll",winmode=0x800) if sys.platform=="win32" else ct.CDLL("libcuda.so.1")
            self.module=PTR()
            status(self.driver.cuModuleLoadData(ct.byref(self.module),ct.c_char_p(blob)),"cuModuleLoadData")
            self.launch=self.driver.cuLaunchKernel
            self.launch.argtypes=[PTR,*([ct.c_uint]*7),PTR,ct.POINTER(PTR),PTR]
            self.launch.restype=INT
            self.functions={}
            for typ,name in ((torch.float32,"f32"),(torch.float16,"f16")):
                for stride,suffix in ((1,"one"),(2,"two")):
                    fn=PTR()
                    status(self.driver.cuModuleGetFunction(ct.byref(fn),self.module,(name+suffix).encode()),"cuModuleGetFunction")
                    self.functions[typ,stride]=fn

    def run(self,x,packed,stride,channels):
        if x.device!=self.device or packed.device!=x.device or x.dtype!=packed.dtype or stride not in (1,2):
            raise ValueError("Incompatible spatial layer state")
        if x.ndim!=4 or x.shape[:2]!=(1,channels) or torch.is_grad_enabled() and x.requires_grad:
            raise ValueError("Single image inference only")
        if x.stride(1)!=1:x=x.contiguous(memory_format=torch.channels_last)
        if packed.shape!=(9*channels,4) or not packed.is_contiguous() or packed.data_ptr()%16:
            raise ValueError("Invalid packed weights")
        h,w=x.shape[2:]
        sy,sx=x.stride()[2:]
        if min(h,w,sy,sx)<=0 or max(h*sy+w*sx+channels,h*w*channels*4)>=2**31:
            raise ValueError("Unsupported spatial strides")
        oh,ow=(h+stride-1)//stride,(w+stride-1)//stride
        out=torch.empty((1,oh,ow,channels*4),device=x.device,dtype=x.dtype)
        n=oh*((ow+1)//2 if stride==1 else ow)*channels
        args=[PTR(x.data_ptr()),PTR(packed.data_ptr()),PTR(out.data_ptr()),INT(h),INT(w),INT(channels),INT(sy),INT(sx)]
        values=(PTR*len(args))(*(ct.addressof(v) for v in args))
        with torch.cuda.device(self.device):
            stream=torch.cuda.current_stream(self.device).cuda_stream
            rc=self.launch(self.functions[x.dtype,stride],(n+127)//128,1,1,128,1,1,0,stream,values,None)
            status(rc,"spatial forward")
        return out.permute(0,3,1,2)

@lru_cache(maxsize=4)
def kernels(device):
    return DeviceKernels(device)

class Spatial(nn.Module):
    def __init__(self,conv):
        super().__init__()
        c=conv.in_channels
        if not (type(conv) is nn.Conv2d and conv.groups==c and conv.out_channels==c*4 and conv.bias is None
                and conv.kernel_size==(3,3) and conv.dilation==(1,1) and conv.padding==(1,1)
                and conv.stride in ((1,1),(2,2)) and conv.padding_mode=="zeros"):
            raise ValueError("Incompatible 3x3 spatial factor")
        self.stride=conv.stride[0]
        self.c=c
        weight=conv.weight.detach().reshape(c,4,9).permute(2,0,1).contiguous().view(9*c,4)
        self.register_buffer("packed",weight)
        self.kernels=kernels(weight.device)
        self.train(False)
    def forward(self,x):
        if self.training:raise RuntimeError("Inference-only implementation")
        return self.kernels.run(x,self.packed,self.stride,self.c)

def install(model):
    if model.training or model.yaml.get("steel_architecture")!="section":
        raise ValueError("Expected an eval student")
    names=model.yaml["spatial_decomposition"]
    if len(set(names))!=len(names) or len(names)!=27:raise ValueError("Unrecognized decomposition")
    for path in names:
        block=model.get_submodule(path)
        block[0]=Spatial(block[0])
    return model

class Detector(V.Runner):
    def __init__(self,bundle,device="cuda:0",mode="mixed",graph=True,use_native=True):
        if mode not in ("nhwc","mixed"):raise ValueError("Channels-last inference only")
        self.meta=V.metadata(bundle)
        ds=self.meta["dataset"]
        self.names=self.meta["names"]
        net=V.network(Path(bundle)/"detector.npz",ds,self.names,device)
        install(net)
        super().__init__(net,ds,V.parameters(bundle),mode,graph,use_native)
