"""Neutral-path checks with a training batch, historical R0 statistics and random optimizer test."""
from scripts.steel_v3 import gain_fit as T,gain_screen as H,gain_formal as F
from scripts.steel_v3.gain_data import B,C,M,OUT
from pathlib import Path
import torch,numpy as np

@torch.no_grad()
def replay():
    ds="neu";k=0
    file=C.R/f"nested_{ds}_student{k}/weights/last.pt"
    net,ck=H.load_checkpoint(file,device="cuda:0",fuse=True)
    net.float().eval().requires_grad_(False)
    assert ck["training_only"] and ck["epoch"]==59 and ck["nesting"]==(ds,"student",k)
    names,o,p=C.training_obs(ds,k,"student",keys=("count","native","boxes","scores"))
    assert C.load(p.parent/"receipt.json")["model"]==C.sha(file)
    x=B.pixels(ds,names[:8],*B.table(ds));y=net(x)[0]
    expected=[v[:n] for v,n in zip(o["native"][:8],o["count"][:8],strict=True)]
    F.A.exact(H.nms(y.clone()),expected)
    models={q:M.Gain(C.WINDOW[ds],C.SHAPE[ds],q).cuda().eval() for q in M.TYPES}
    all_rows=H.read_all(models,y,x)
    torch.testing.assert_close(all_rows["full"],models["gain"](y,x),rtol=0,atol=0)
    _,_,b,geo,logits=models["gain"].localize(y,x)
    coord=torch.cat([b[...,:2]-b[...,2:4]*.5,b[...,:2]+b[...,2:4]*.5],-1)
    eq=(coord.cpu().numpy()==o["boxes"][:8,:M.K]).all(-1)
    assert eq.mean()>.99
    for arm,z in all_rows.items():
        assert z.isfinite().all() and (z[:,2:4]>0).all() and z[:,4:].amin()>=0 and z[:,4:].amax()<=1
        assert len(H.nms(z.clone()))==8
    return dict(names=names[:8],top64_same=int(eq.sum()),total=int(eq.size),records_exact=True,variants=len(all_rows))
def check():
    T.init();torch.manual_seed(744)
    a=replay()
    for q in M.TYPES:
        m=M.Gain(C.WINDOW["neu"],C.SHAPE["neu"],q).cuda()
        fake=[torch.rand(*s,device="cuda") for s in ((48,2,8*M.N+18),(48,2,21),(48,2,21),(48,2,21),(48,2),(48,3))]
        fake[3]=fake[3].softmax(-1)
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
        val=T.optimize(m,fake,opt,q)
        assert torch.isfinite(val) and all(w.isfinite().all() for w in m.parameters())
    print("neutral path",a,T.P.flags(),flush=True)
    C.save(OUT/"smoke.json",dict(training_neutral=a,flags=T.P.flags(),optimizer="random-data-only",
        files=C.hashes([Path(u.__file__) for u in (T,H,F,F.R,T.D,T.P,M)]+[Path(__file__)])))
if __name__=="__main__":check()
