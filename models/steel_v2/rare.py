"""Training-only class-conditional shape costs. The exported detector is unchanged."""
import torch
from ultralytics.utils.tal import make_anchors
from models.regression import SpanDetectionLoss

class RareLoss(SpanDetectionLoss):
    def __init__(self,base,strength):
        # Share the already constructed assignment, loss, stride and integral distribution.
        assert isinstance(base,SpanDetectionLoss) and base.mode=="span" and base.class_weights is None
        self.__dict__.update(vars(base))
        self.strength=torch.as_tensor(strength,device=self.device,dtype=torch.float32)
        assert len(self.strength)==self.nc and self.strength.min()>=0 and self.strength.max()<=2
        self.totals=[]

    @torch.no_grad()
    def coefficients(self,boxes,scores,fg):
        # scores are TAL soft targets, not probabilities supplied by the student.
        quality,category=scores.float().max(-1)
        wh=(boxes[...,2:]-boxes[...,:2]).float().clamp_min(1.e-4)
        long=wh.amax(-1)
        short=wh.amin(-1)
        hit=fg & (quality>0)
        prior=self.strength[category]
        extra=prior/(1.+(4.*short/long).pow(6))*hit
        w=1.+extra
        weighted=scores*w.unsqueeze(-1)
        thin=(long>=4.*short)&hit
        z=quality*w
        # Only this diagnostic uses the GC10 welding class index. It is independent of the loss.
        ordinary=thin&(category!=self.nc-1)
        self.totals.append(torch.stack([hit.sum(),thin.sum(),ordinary.sum(),quality.sum(),z.sum(),
                     (quality*thin).sum(),(z*thin).sum(),(quality*ordinary).sum(),(z*ordinary).sum(),
                     extra.max(),extra.sum()]).detach())
        return extra,weighted

    def get_assigned_targets_and_loss(self,preds,batch,**kwargs):
        scores=preds["scores"].permute(0,2,1).contiguous()
        dist=preds["boxes"].permute(0,2,1).contiguous()
        feats=preds["feats"]
        anchors,stride=make_anchors(feats,self.stride,.5)
        size=torch.tensor(feats[0].shape[2:],device=self.device,dtype=scores.dtype)*self.stride[0]
        rows=torch.cat((batch["batch_idx"].reshape(-1,1),batch["cls"].reshape(-1,1),batch["bboxes"]),1)
        targets=self.preprocess(rows.to(self.device),len(scores),scale_tensor=size[[1,0,1,0]])
        classes,gt=targets.split((1,4),2)
        mask=gt.sum(2,keepdim=True).gt_(0.)
        decoded=self.bbox_decode(anchors,dist)
        _,boxes,y,fg,ind=self.assigner(scores.detach().sigmoid(),(decoded.detach()*stride).type(gt.dtype),
                                       anchors*stride,classes,gt,mask,**kwargs)
        extra,weighted=self.coefficients(boxes,y,fg)
        normalizer=weighted.sum().clamp_min(1)
        loss=torch.zeros(3,device=self.device)
        original=self.bce(scores,y.to(scores.dtype))
        loss[1]=(original*(1.+extra.unsqueeze(-1)*(y>0))).sum()/normalizer
        loss[0],loss[2]=self.bbox_loss(dist,decoded,anchors,boxes/stride,weighted,normalizer,fg,size,stride)
        loss[0]*=self.hyp.box
        loss[1]*=self.hyp.cls
        loss[2]*=self.hyp.dfl
        return (fg,ind,boxes,anchors,stride),loss,dict(zip(self.loss_names,loss.detach(),strict=True))

    def drain_cost(self):
        values=torch.stack(self.totals).detach().cpu().numpy()
        self.totals.clear()
        return values
