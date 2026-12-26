"""No model fitting. Test that position-specific cross-section information is measurable."""
from scripts.steel_v2 import common as C
from scripts.crossfit.capture import pixels
from models.steel_v3 import sections as P
from scripts.metrics import groups
from pathlib import Path
import torch,numpy as np
from scipy.stats import spearmanr

@torch.inference_mode()
def run():
    C.guard();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    t=C.load(C.FOLDS["neu"])["images"];names=sorted(t)
    layer=P.Section(C.WINDOW["neu"],C.SHAPE["neu"]).cuda()
    parts=[];errors=[]
    for a in range(0,len(names),16):
        sample=names[a:a+16]
        labs=C.labels("neu",sample)
        x=pixels(sample)
        for f,r in enumerate(labs):
            ids=np.flatnonzero(groups(r)["slender"])
            if not len(ids):continue
            b=torch.tensor(r["truth"],device=x.device).index_select(0,torch.as_tensor(ids,device=x.device))
            w=b[:,2:]-b[:,:2];axis=w.argmin(-1)
            uv=torch.nn.functional.one_hot(axis,2).float()*w
            pos=[(0,0),(-.12,0),(.12,0),(0,-.20),(0,.20)]
            probe=torch.stack([b+torch.cat((uv*(u-v/2),uv*(u+v/2)),-1) for u,v in pos],0)
            z=layer.patches(x[f:f+1],probe.reshape(1,-1,4)).reshape(len(pos),len(b),2,P.M,P.N)
            z=z[:,torch.arange(len(b),device=x.device),axis]
            parts.append(z.cpu())
    z=torch.cat(parts,1).cuda()
    assert z.shape==(5,559,P.M,P.N)
    m,c,_=layer.matrices(z)
    mm,cc,_=layer.matrices(1.-z)
    e1=max((mm-m).abs().max().item(),(cc-c).abs().max().item())
    mr,cr,_=layer.matrices(z.flip(-1))
    e2=max((mr-m.flip([-2,-1])).abs().max().item(),(cr-c.flip([-2,-1])).abs().max().item())
    assert max(e1,e2)<.00025
    def energy(a):
        # Expected squared difference of positions i,j. No learned regression function.
        diag=a.diagonal(dim1=-1,dim2=-2)
        d=diag.unsqueeze(-1)+diag.unsqueeze(-2)-2*a
        v=torch.linspace(-.9,.9,P.N,device=a.device)
        l=(v<-.6);r=(v>.6);center=(v.abs()<.2)
        response=.5*(d[...,l].mean(-1)+d[...,r].mean(-1))-.5*d[...,l,:][...,r].mean((-1,-2))[...,None]
        response=response.relu()*(v.abs()<.65)
        weight=response/(1.e-6+response.sum(-1,keepdim=True))
        u=(weight*v).sum(-1)
        width=(weight*(v-u[...,None]).square()).sum(-1).sqrt()
        return u.cpu().numpy(),width.cpu().numpy()
    def summary(a):
        u,w=energy(a)
        return dict(center_direction=float(np.mean(u[1]>u[2])),width_direction=float(np.mean(w[3]>w[4])),
                    median_center_drift=np.median(u[1]-u[2]),median_spread_change=np.median(w[3]-w[4]))
    def power(a):
        diag=torch.diag_embed(a.diagonal(dim1=-1,dim2=-2))
        return float(((a-diag).square().sum((-1,-2))/a.square().sum((-1,-2)).clamp_min(1e-8)).median())
    stats=dict(only_train=True,n=559,exact_inputs=list(map(list,pos)),inversion_error=e1,reverse_error=e2,
        total=summary(m+c),same_mean_only=summary(m),residual_only=summary(c),residual_off_diag_fraction=power(c),
        files=C.hashes([Path(__file__),Path(P.__file__),C.FOLDS["neu"],C.ROOT/"scripts/crossfit/capture.py"]))
    print(stats,flush=True)
    C.save(C.ROOT/"reports/steel_v3/parity/training_probe.json",stats)

if __name__=="__main__":run()
