"""Compile a fixed bundled kernel in RAM with the CUDA runtime compiler bundled with PyTorch."""
from pathlib import Path
import hashlib, os, sys
import ctypes as ct

SOURCE=Path(__file__).with_name("depth.cu")
PTR=ct.c_void_p
INT=ct.c_int

def status(rc,name):
    if rc:raise RuntimeError(f"{name} failed with CUDA status {rc}")

def library(torch_folder):
    path=Path(torch_folder).resolve()
    if sys.platform=="win32":
        folder=path/"lib"
        files=sorted(p for p in folder.glob("nvrtc64_*.dll") if ".alt." not in p.name)
    else:
        folder=path.parent/"nvidia/cuda_nvrtc/lib"
        files=sorted(folder.glob("libnvrtc.so.*"))
    if not files:raise FileNotFoundError("The optional kernel requires NVRTC from the same CUDA distribution as PyTorch")
    return files[0]

def compile_code(torch_folder,cap):
    if cap<80:raise ValueError("Expected SM 80 or later")
    location=library(torch_folder)
    if sys.platform=="win32":
        with os.add_dll_directory(str(location.parent)):
            cuda=ct.CDLL(str(location))
    else:cuda=ct.CDLL(str(location))
    program=PTR()
    major,minor=INT(),INT()
    opts=[b"--std=c++17",("--gpu-architecture=sm_"+str(int(cap))).encode(),b"--fmad=true"]
    options=(ct.c_char_p*len(opts))(*opts)
    code=SOURCE.read_bytes()
    status(cuda.nvrtcVersion(ct.byref(major),ct.byref(minor)),"version")
    if sys.platform=="win32":
        builtins=location.parent/f"nvrtc-builtins64_{major.value}{minor.value}.dll"
        loaded_builtins=ct.CDLL(str(builtins))
    status(cuda.nvrtcCreateProgram(ct.byref(program),code,b"depth.cu",0,None,None),"create")
    try:
        rc=cuda.nvrtcCompileProgram(program,len(opts),options)
        length=ct.c_size_t()
        status(cuda.nvrtcGetProgramLogSize(program,ct.byref(length)),"log size")
        log=ct.create_string_buffer(length.value)
        status(cuda.nvrtcGetProgramLog(program,log),"log")
        msg=log.value.decode("utf8","replace")
        if rc:raise RuntimeError(f"NVRTC failed ({rc}) {msg}")
        status(cuda.nvrtcGetCUBINSize(program,ct.byref(length)),"cubin size")
        data=ct.create_string_buffer(length.value)
        status(cuda.nvrtcGetCUBIN(program,data),"cubin")
        return data.raw,dict(compiler=location.name,source=hashlib.sha256(code).hexdigest(),
             version=[major.value,minor.value],options=[x.decode() for x in opts],log=msg,length=length.value,
             cubin=hashlib.sha256(data.raw).hexdigest())
    finally:status(cuda.nvrtcDestroyProgram(ct.byref(program)),"destroy")
