"""Substitute only the overlap of eligible positives. Deployment has no additional code path."""
import torch
from torch import nn
from ultralytics.utils.metrics import bbox_iou
from models.interval.geometry import joint

FIELDS=("item","cell","stride","class","mass","x1","y1","x2","y2","px1","py1","px2","py2",
        "native","substitute","ciou","ax","ay")
SUMMARY=("den","base","delta","box","dfl","positions","eligible","positive_mass","bf16")


class ConditionalOverlap(nn.Module):
    """Wrap the installed loss to retain its exact DFL, CIoU and task-alignment weights."""
    def __init__(self,native,axis):
        super().__init__()
        assert axis in ("short","along","none")
        self.native=native
        self.axis=axis
        self.observations=[]
        self.sample=None

    def forward(self,pred_dist,pred_bboxes,anchor_points,target_bboxes,target_scores,
                target_scores_sum,fg_mask,imgsz,stride):
        box,dfl=self.native(pred_dist,pred_bboxes,anchor_points,target_bboxes,target_scores,
                            target_scores_sum,fg_mask,imgsz,stride)
        with torch.no_grad():
            a=target_bboxes[...,2:].float()-target_bboxes[...,:2].float()
            ok=(a.amax(-1)>=4*a.amin(-1))&fg_mask&(target_scores.amax(-1)>0)
            item,cell=torch.where(ok)
            q,c=target_scores[item,cell].float().max(-1)
            g=target_bboxes[item,cell].float()
        p=pred_bboxes[item,cell]
        original=bbox_iou(p,g,xywh=False).flatten()
        if self.axis=="none":
            alternative=original
            delta=box.new_zeros(())
        else:
            alternative=joint(p.float(),g,self.axis).flatten()
            delta=((original-alternative)*q).sum()/target_scores_sum
        result=box+delta
        with torch.no_grad():
            ci=bbox_iou(p,g,xywh=False,CIoU=True).flatten()
            rows=torch.stack((item,cell,stride[cell,0],c,q,*g.T,*p.float().T,original,alternative,ci,
                              *anchor_points[cell].float().T),1).float()
            val=box.new_tensor([len(pred_bboxes),len(cell),int(pred_bboxes.dtype==torch.bfloat16)])
            stats=torch.stack((target_scores_sum,box,delta,result,dfl,fg_mask.sum(),val[1],target_scores.sum(),val[2])).float()
            if self.sample is None and len(cell):
                i,j=torch.where(fg_mask)
                full=target_bboxes[i,j].float()
                before=anchor_points[j].float()
                extra=torch.cat((before-full[:,:2],full[:,2:]-before,
                              stride[j].float(),target_scores[i,j].sum(-1,keepdim=True).float(),pred_dist[i,j].float()),1)
                # Record the actual autocast result type for the same log-softmax as the native DFL head.
                inner=pred_dist[i,j].reshape(-1,16)
                precision=torch.nn.functional.log_softmax(inner,dim=1).dtype
                assert precision in (torch.bfloat16,torch.float32)
                self.sample=(len(self.observations),pred_dist[item,cell].detach().float(),extra,
                             int(precision==torch.bfloat16))
            self.observations.append((rows,stats))
        return result,dfl

    @torch.no_grad()
    def drain(self):
        assert self.observations and self.sample is not None
        stats=torch.stack([b for _,b in self.observations]).cpu().numpy()
        rows=torch.cat([torch.cat((a.new_full((len(a),1),float(j)),a),1)
                        for j,(a,_) in enumerate(self.observations)],0).cpu().numpy()
        idx,sample,extra,is_bf=self.sample
        self.sample=None
        self.observations.clear()
        return dict(rows=rows,batches=stats,sample=sample.cpu().numpy(),sample_batch=idx,full=extra.cpu().numpy(),
                    bf16_logp=is_bf,columns=("batch",*FIELDS),batch_fields=SUMMARY)
