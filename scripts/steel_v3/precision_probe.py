"""Determine which backend flags reproduce the archived outer student. Train frames only."""
from scripts.steel_v3 import pair_screen as H
from scripts.steel_v3.pair_fit import C
from pathlib import Path
import numpy as np,torch

def flags():
    return dict(deterministic=torch.are_deterministic_algorithms_enabled(),tf32_cudnn=torch.backends.cudnn.allow_tf32,
       tf32_matmul=torch.backends.cuda.matmul.allow_tf32,benchmark=torch.backends.cudnn.benchmark)

@torch.inference_mode()
def probe():
    C.guard();torch.set_num_threads(2)
    defaults=flags()
    a,b=H.B.table("neu")
    ns,o,p=C.training_obs("neu",0,"student")
    x=H.B.pixels("neu",ns[:8],a,b)
    file=C.R/"nested_neu_student0/weights/last.pt"
    assert C.sha(file)==C.load(p.parent/"receipt.json")["model"]
    records=[]
    for det,tf in ((False,True),(True,False),(True,True),(False,False)):
        torch.use_deterministic_algorithms(det)
        torch.backends.cudnn.allow_tf32=tf
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        net,_=H.load_checkpoint(file,device="cuda:0",fuse=True)
        net.float().eval().requires_grad_(False)
        rows=H.nms(net(x)[0])
        ref=[q[:n] for q,n in zip(o["native"][:8],o["count"][:8])]
        eq=sum(int(np.array_equal(q,z)) for q,z in zip(rows,ref))
        entry=dict(flags=flags(),equal=eq,n=8,first=rows[0][0].tolist(),expected=ref[0][0].tolist())
        print(entry,flush=True)
        records.append(entry)
    doc=dict(training_only=True,original_defaults=defaults,replay=records,frames=ns[:8],
        files=C.hashes([Path(__file__),file,p,H.LOCK,C.R/"steel3_parity_neu.err",C.R/"steel3_parity_neu.log"]))
    C.save(H.OUT/"backend.json",doc)
if __name__=="__main__":probe()
