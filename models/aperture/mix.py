"""Training-only texture mixing with low-rank projection of short-axis profile constraints."""
import numpy as np
import torch
from models.aperture.space import frame,basis

MODES=("keep","off","free","swap")
COLUMNS=("batch","item","donor","total","horizontal","vertical","rank_x","rank_y",
         "source_rms","keep_rms","swap_rms","free_rms","common","actual","clipped",
         "profile_max","mean_abs","max_rms_diff","pixels")
FIELDS=("photo_in","photo_donor","photo_out","photo_gt","photo_row")

def windows(boxes,ids,n,count):
    active=[];wx=[];wy=[];info=[]
    for i in range(count):
        selection=boxes[ids==i]
        hx,hy=frame(selection,n)
        if hx.shape[1]+hy.shape[1]==0:continue
        x,y=basis(hx),basis(hy)
        active.append(i)
        wx.append(x);wy.append(y)
        info.append((i,(i+1)%count,len(selection),hx.shape[1],hy.shape[1],x.shape[1],y.shape[1]))
    return active,wx,wy,info

def batched(v,device):
    size=max(1,max(a.shape[1] for a in v))
    result=np.zeros((len(v),len(v[0]),size))
    for mat,x in zip(result,v):mat[:,:x.shape[1]]=x
    return torch.as_tensor(result,device=device)

def linear(d,x,y):
    z=d-d.bmm(x).bmm(x.transpose(1,2))
    z=z-y.bmm(y.transpose(1,2).bmm(z))
    p=1.-x.bmm(x.sum(1).unsqueeze(-1))
    q=1.-y.bmm(y.sum(1).unsqueeze(-1))
    k=q*p.transpose(1,2)
    den=k.square().sum((1,2),keepdim=True)
    gain=z.sum((1,2),keepdim=True)/den.clamp_min(1.e-14)
    return z-k*torch.where(den>1.e-14,gain,0.)

def rms(a):
    return torch.sqrt(a.square().mean((1,2)))

@torch.no_grad()
def perturb(images,boxes,ids,mode,batch,save):
    assert mode in MODES and mode!="off"
    b,c,h,w=images.shape
    assert c==3 and h==w and b>1 and images.dtype==torch.float32
    dev=images.device
    active,wx,wy,info=windows(boxes,ids,h,b)
    if not active:return images,None,{}
    idx=torch.tensor(active,device=dev)
    dest=(idx+1)%b
    x=batched(wx,dev);y=batched(wy,dev)
    colors=images.double()*255.
    gray=colors.mean(1)
    source=torch.fft.rfft2(gray)
    u=source.index_select(0,idx);v=source.index_select(0,dest)
    mag=u.abs()
    spec=(.5*(v.abs()-mag)/mag.clamp_min(1.e-10))*u
    spec.masked_fill_(mag<=1.e-10,0.)
    spec[:,0,0]=0
    d=torch.fft.irfft2(spec,s=(h,w))
    free=d-d.mean((1,2),keepdim=True)
    a=linear(d,x,y)
    bswap=linear(d,y,x)
    raw,ra,rb,rf=map(rms,(d,a,bswap,free))
    target=torch.minimum(ra,torch.minimum(rb,rf))
    key=("keep","swap","free").index(mode)
    proposal=(a,bswap,free)[key]
    delta=proposal*(target/(ra,rb,rf)[key].clamp_min(1.e-14))[:,None,None]
    residual=torch.maximum(delta.bmm(x).abs().flatten(1).amax(1),y.transpose(1,2).bmm(delta).abs().flatten(1).amax(1))
    origin=colors.index_select(0,idx)
    output=origin+delta[:,None]
    clipped=((output<0)|(output>255)).double().mean((1,2,3))
    final=(output.clamp(0.,255.)/255.).float()
    result=images.index_copy(0,idx,final)
    actual=rms((final.double()*255.-origin).mean(1))
    ext=torch.stack((raw,ra,rb,rf,target,actual,clipped,residual,delta.mean((1,2)).abs(),
                     (rms(delta)-target).abs(),torch.full_like(ra,float(h*w))),dim=1)
    header=torch.as_tensor([(batch,*t)for t in info],device=dev,dtype=ext.dtype)
    rows=torch.cat((header,ext),1)
    assert rows.shape==(len(active),len(COLUMNS))
    example={}
    if save:
        a0=active[0]
        example=dict(photo_in=images[a0].cpu().numpy(),photo_donor=images[(a0+1)%b].cpu().numpy(),
                     photo_out=final[0].cpu().numpy(),photo_gt=boxes[ids==a0].copy(),photo_row=rows[0].cpu().numpy())
    return result,rows,example

class Track:
    def __init__(self,mode,epoch):
        self.mode=mode;self.epoch=epoch
        self.rows=[];self.example={}
        self.enabled=mode!="off" and epoch<=50
        self.batches=0
    def feed(self,batch):
        self.batches+=1
        if not self.enabled:return batch
        images=batch["img"]
        boxes=batch["bboxes"].detach().double().cpu().numpy()*images.shape[-1]
        ids=batch["batch_idx"].detach().cpu().numpy().astype(int).reshape(-1)
        new,rec,ex=perturb(images,boxes,ids,self.mode,self.batches-1,not bool(self.example))
        if rec is not None:self.rows.append(rec)
        self.example.update(ex)
        batch["img"]=new
        return batch
    def close(self):
        assert not self.enabled or (self.rows and self.example)
        rows=torch.cat(self.rows).cpu().numpy() if self.rows else np.zeros((0,len(COLUMNS)))
        return dict(photo=rows,photo_columns=np.array(COLUMNS),photo_batches=self.batches,**self.example)
