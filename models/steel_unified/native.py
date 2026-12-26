"""Optional CPU implementation of dense strip sampling and a compact two-tree readout."""
from pathlib import Path
import ctypes as ct
import sys,os,json,hashlib,shutil,subprocess
import numpy as np
from models.steel_v2 import native as N,priority as P, edges as E
from models.contour_fast import native as K
from models.contour import forest

HERE=Path(__file__).resolve().parent
FILES=(HERE/"encoder.cpp",HERE/"measure.cpp",N.SOURCE,K.CPP)
LIB="unified.dll" if sys.platform=="win32" else "libunified.so"
FLAGS=N.FLAGS+("-march=native",)
def signature():
    return hashlib.sha256((' '.join(FLAGS)+sys.platform+''.join(N.sha(p) for p in FILES)).encode()).hexdigest()
def dest():
    return HERE.parents[1]/"runs/steel_unified/kernels"/signature()[:20]
def checked():
    folder=dest()
    r=json.loads((folder/"build.json").read_text("utf8"))
    dll=folder/LIB
    if r["file"]!=N.sha(dll) or r["source"]!=signature() or dll.resolve()!=dll:
        raise RuntimeError("Invalid local kernel build")
    return dll
def compile_ext():
    out=dest()
    if not (out/"build.json").is_file():
        compiler=Path("C:/msys64/ucrt64/bin/g++.exe")
        if not compiler.is_file():compiler=Path(shutil.which("g++") or "")
        if not compiler.is_file():raise FileNotFoundError("Install a local g++ or use the reference backend")
        env={**os.environ,"PATH":str(compiler.parent)+os.pathsep+os.environ.get("PATH","")}
        out.mkdir(parents=True,exist_ok=True)
        if (out/LIB).exists():raise FileExistsError(out/LIB)
        version=subprocess.check_output([str(compiler),"--version"],text=True,env=env).splitlines()[0]
        subprocess.run([str(compiler),*FLAGS,str(FILES[0]),"-o",str(out/LIB)],cwd=out,env=env,check=True)
        with (out/"build.json").open("x",encoding="utf8") as f:
            json.dump(dict(compiler=version,source=signature(),file=N.sha(out/LIB),flags=list(FLAGS)),f,indent=2)
    print(checked())

def pack(net):
    tensors=[]
    for i in (0,3,6):
        conv,bn=net.encode[i:i+2]
        gain=bn.weight/(bn.running_var+bn.eps).sqrt()
        tensors.extend([(conv.weight*gain[:,None,None]).permute(2,1,0),bn.bias-bn.running_mean*gain])
    for i in (0,2,4):
        module=net.read[i]
        tensors.extend([module.weight.T,module.bias])
    return np.concatenate([u.detach().cpu().numpy().ravel() for u in tensors]).astype(np.float32)

class Kernel:
    nms=N.Kernel.nms
    profiles=K.Kernel.profiles
    def __init__(self,net,trees):
        dll=ct.CDLL(str(checked()))
        i,v,f32,i32=ct.c_int,ct.c_void_p,K.ptr(np.float32),K.ptr(np.int32)
        t=ct.POINTER(N.Forest)
        dll.suppress.argtypes=[v,i,i,v,v]
        dll.profile_grid.argtypes=[i32,f32,i,f32,f32,f32]
        dll.profile_rows.argtypes=[f32,f32,i,f32,f32]
        dll.encode_sides.argtypes=[f32,i,f32,f32,f32,i,f32]
        dll.unified.argtypes=[f32,i,f32,f32,t,t,f32]
        self.dll=dll
        self.packed=pack(net)
        self.pos=N.Forest(forest.read(trees,"box"))
        self.score=N.Forest(forest.read(trees,"score"))
    def features(self,rows,win,im):
        n=int((rows[:24,4]>=E.MIN).sum())
        obs=dict(native=np.zeros((1,300,6),np.float32),window=np.asarray([win],np.int32),
                 image=im[None],count=[len(rows)])
        obs["native"][0,:len(rows)]=rows
        mask=obs["native"][:,:24,4]>=E.MIN
        z=np.empty((n,4,4),np.float32)
        if n:
            raw=self.profiles(obs,mask)
            ret=self.dll.encode_sides(self.packed,self.packed.size,raw,rows,N.f32(win),n,z)
            if ret:raise RuntimeError("Side network failure",ret)
        return z
    def apply(self,rows,window,z,ratio,blend):
        if not len(rows):return rows.copy()
        k=min(24,len(rows))
        output=np.empty((k,5),np.float32)
        if z.shape!=(int((rows[:k,4]>=E.MIN).sum()),4,4):raise ValueError("Mismatched features")
        n=self.dll.unified(rows,k,N.f32(window),z,ct.byref(self.pos),ct.byref(self.score),output)
        if n!=len(z):raise RuntimeError("Readout failure",n)
        b=rows[:,:4].copy()
        s=rows[:,4].copy()
        if n:
            size=np.maximum(b[:n,2:]-b[:n,:2],1.)
            b[:n]+=E.SIGN*np.tile(size,2)*output[:n,:4]
            p=s[:n]
            t=np.clip((p-E.MIN)/.042,0.,1.)*blend
            s[:n]=p**(1.-t)*(output[:n,4]**t)
        b=P.clip(b,window)
        return P.reorder(rows,b,P.risk(s,P.weight(P.aspect(b)),ratio))
if __name__=="__main__":compile_ext()
