"""Invertible paired-distance companding for the two coarse detection maps."""
import torch
from torch import nn
from ultralytics.nn.modules.block import DFL
from ultralytics.utils.loss import BboxLoss,v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist,dist2bbox
from models.regression import map_distances

KINDS=("tied","fixed","span")
B=14.99
# Static reserve for 2,000 coarse positions at 640. Original span counted separately.
EXTRA_COST=2000*48

def remap(x,kind,inverse):
    if kind=="span":return x
    s=x[...,:2]+x[...,2:]
    t=s.detach().flip(-1).clamp_max(B) if kind=="tied" else torch.full_like(s,B)
    # Each pair is scaled together. Compute the ratios safely, including at s == 0.
    numerator=(t-s).relu()
    den=torch.where(s>0,s,torch.ones_like(s))
    if inverse:
        scale=1.-.5*torch.minimum(s,numerator)/den
    else:
        scale=1.+torch.minimum(s,numerator/3.)/den
    return x*torch.cat((scale,scale),-1)

def encode(x,stride,kind):
    native=torch.where(stride==16,map_distances(x,"span",inverse=False),x).clamp_min(0)
    return torch.where(stride==8,native,remap(native,kind,False))

def decode(x,kind):
    n=x.shape[1]//21
    fine,coarse=x.split((16*n,5*n),1)
    mid,end=remap(coarse.float(),kind,True).split((4*n,n),1)
    mid=map_distances(mid,"span",inverse=True)
    return torch.cat((fine,mid.to(x.dtype),end.to(x.dtype)),dim=1)

class BandProjection(DFL):
    def __init__(self,integral,kind):
        nn.Module.__init__(self)
        assert type(integral) is DFL and kind in KINDS
        self.c1=integral.c1
        self.conv=integral.conv
        self.mode=kind

    def forward(self,x):
        raw=super().forward(x).transpose(1,2)
        return decode(raw,self.mode).transpose(1,2)

class BandRegression(BboxLoss):
    def __init__(self,n,kind):
        super().__init__(n)
        self.kind=kind
        self.steps=[]

    def forward(self,pred_dist,pred_bboxes,anchor_points,target_bboxes,target_scores,
                target_scores_sum,fg_mask,imgsz,stride):
        idx=fg_mask.nonzero(as_tuple=True)
        truth=target_bboxes[idx].float()
        pred=pred_bboxes[idx]
        weight=target_scores[idx].sum(-1,keepdim=True)
        overlap=bbox_iou(pred,truth,xywh=False,CIoU=True)
        loss_box=((1.-overlap)*weight).sum()/target_scores_sum
        raw=bbox2dist(anchor_points[idx[1]].float(),truth)
        coded=encode(raw,stride[idx[1]],self.kind)
        logits=pred_dist[idx].reshape(-1,self.dfl_loss.reg_max)
        dfl=self.dfl_loss(logits,coded)
        if torch.is_grad_enabled():
            # DFLoss clamps target in place. Store the actual, post-clamp soft target coordinates.
            with torch.no_grad():
                self.steps.append(torch.cat((raw,coded,weight.float(),dfl.detach().float()),1))
        return loss_box,(dfl*weight).sum()/target_scores_sum

    def capture(self):
        out=torch.cat(self.steps,dim=0).cpu().numpy()
        self.steps.clear()
        return out

class BandLoss(v8DetectionLoss):
    def __init__(self,model,kind):
        super().__init__(model)
        self.kind=kind
        self.bbox_loss=BandRegression(self.reg_max,kind).to(self.device)

    def bbox_decode(self,anchor_points,pred_dist):
        distribution=pred_dist.unflatten(-1,(4,self.reg_max)).softmax(-1)
        distances=distribution.matmul(self.proj.to(pred_dist.dtype))
        return dist2bbox(decode(distances,self.kind),anchor_points,xywh=False)

def make(model,kind):
    head=model.model[-1]
    assert head.reg_max==16 and head.stride.tolist()==[8.,16.,32.]
    head.dfl=BandProjection(head.dfl,kind)
    return BandLoss(model,kind)
