"""Counteract the part of a feature residual that can be explained by transverse displacements."""
import torch
from torch.nn import functional as F
from models.transverse.projection import energy,dot

COLUMNS=("batch","item","anchor","stride","target","width","height","teacher","squared","ex","ey")
BATCH=("count","thin","base_box","base_cls","base_dfl","unprojected","short","long","add","total_box")
MODES=("none","full","short","along")


def spatial_scores(s,t):
    """Per local receptive field, accumulate residual and two projection norms. One 5 x 5 footprint."""
    r=s-t
    z=torch.cat([dot(t,t),dot(r,r),energy(r,t,0),energy(r,t,1)],1)
    return F.avg_pool2d(z,5,1,padding=2,count_include_pad=True,divisor_override=1).flatten(2)


def reduce_loss(score,width,height,mode):
    assert mode in MODES
    norm,err,x,y=score.unbind(1)
    weight=norm.clamp_min(1.e-6).reciprocal()
    slim=(torch.maximum(width,height)>=4*torch.minimum(width,height))&(torch.minimum(width,height)>0)
    short=torch.where(width<height,x,y)
    along=torch.where(width<height,y,x)
    general=(weight*err).sum()/max(1,len(width))
    den=slim.sum().clamp_min(1)
    cross=(weight*short*slim).sum()/den
    other=(weight*along*slim).sum()/den
    loss={"none":general.new_zeros(()),"full":general,"short":general+cross,"along":general+other}
    return loss[mode],general,cross,other,slim


def excerpt(t,s,item,index):
    """Store a true 5x5 input patch with a one-pixel teacher halo for independent replay."""
    n,c,h,w=t.shape
    y,x=divmod(index,w)
    yy=torch.arange(y-3,y+4,device=t.device).clamp(0,h-1)
    xx=torch.arange(x-3,x+4,device=t.device).clamp(0,w-1)
    take=lambda a:a[item][:,yy[:,None],xx[None,:]]
    return torch.stack([take(t),take(s)]).float().detach().cpu().numpy()


class Transfer:
    """A plain Python wrapper, installed only after construction of the student EMA."""
    def __init__(self,base,teacher,mode):
        assert mode in MODES and not teacher.training and not any(p.requires_grad for p in teacher.parameters())
        assert teacher.model[-1].nc==base.nc and teacher.model[-1].stride.tolist()==base.stride.tolist()==[8,16,32]
        self.teacher=teacher
        self.base=base
        self.bbox_loss=base.bbox_loss
        self.mode=mode
        self.observations=[]
        self.example={}

    def __call__(self,predictions,batch):
        if not torch.is_grad_enabled():
            return self.base(predictions,batch)
        assert not self.teacher.training
        y=self.base.parse_output(predictions)
        anchors,loss,_=self.base.get_assigned_targets_and_loss(y,batch)
        with torch.no_grad():
            t=self.base.parse_output(self.teacher(batch["img"]))["feats"]
        with torch.autocast(device_type=batch["img"].device.type,enabled=False):
            added=self.compute(y["feats"],t,anchors,loss)
            result=loss+torch.stack((added,added.new_zeros(()),added.new_zeros(())))
        return result*len(batch["img"]),dict(zip(self.base.loss_names,result.detach(),strict=True))

    def compute(self,feats,ref,assignment,native):
        fg,gt,boxes,_,steps=assignment
        item,grid=fg.nonzero(as_tuple=True)
        w,h=(boxes[item,grid,2:].float()-boxes[item,grid,:2].float()).unbind(1)
        stride=steps[grid,0]
        sums=torch.cat([spatial_scores(s.float(),t.float()) for s,t in zip(feats,ref,strict=True)],dim=2)
        a=sums[item,:,grid]
        add,general,short,along,thin=reduce_loss(a,w,h,self.mode)
        with torch.no_grad():
            j=len(self.observations)
            logs=torch.stack([grid.new_full(grid.shape,j),item,grid,stride,gt[item,grid],w,h,*a.unbind(1)],1).float()
            scalars=torch.stack([add.new_tensor(len(grid)),thin.sum(),*native.unbind(0),general,short,along,add,native[0]+add]).float()
            if not self.example and len(item):
                k=int(thin.float().argmax())
                scale=int(stride[k])
                level=(8,16,32).index(scale)
                offset=(0,6400,8000)[level]
                patch=excerpt(ref[level],feats[level],int(item[k]),int(grid[k])-offset)
                self.example=dict(patch=patch,selected=logs[k].cpu().numpy())
            self.observations.append((logs,scalars))
        return add

    def drain(self):
        import numpy as np
        rows,batches=zip(*self.observations)
        ans=dict(rows=torch.cat(rows).cpu().numpy(),batches=torch.stack(batches).cpu().numpy(),
                 columns=np.asarray(COLUMNS),batch_columns=np.asarray(BATCH),**self.example)
        self.observations.clear()
        self.example={}
        return ans
