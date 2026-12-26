"""Two complete teachers, identical anchors and distinct physical distance codings."""
import torch


def iou(candidates,truth):
    """Broadcast in xyxy order. Endpoints are independent of all model-specific DFL bins."""
    lo=torch.maximum(candidates[...,:2],truth[...,:2])
    hi=torch.minimum(candidates[...,2:],truth[...,2:])
    intersection=(hi-lo).clamp_min(0).prod(-1)
    areas=lambda x:(x[...,2:]-x[...,:2]).clamp_min(0).prod(-1)
    return intersection/(areas(candidates)+areas(truth)-intersection).clamp_min(1.e-12)


def projection(a,b,t,along=False):
    """Maximize 2-D overlap on both conditional segments. Equal scores prefer a whole source."""
    assert a.shape==b.shape==t.shape and a.shape[-1]==4 and a.ndim==2
    horiz=(t[:,2]-t[:,0])>=(t[:,3]-t[:,1])
    k=(~horiz if along else horiz).long()
    # k is the coordinate of the projected interval (0 = x). Each end has a single possible crossing.
    which=torch.stack((k,k+2),1)
    x=a.gather(1,which)
    step=b.gather(1,which)-x
    target=t.gather(1,which)
    valid=step!=0
    nv=torch.where(valid,step,torch.ones_like(step))
    param=torch.where(valid,(target-x)/nv,torch.zeros_like(step)).clamp(0,1)
    active=(k[:,None]==torch.arange(2,device=t.device)).repeat(1,2)
    # Candidates 0,1 are whole sources. Candidates 2,3 swap the long interval.
    swapped1=torch.where(active,b,a)
    swapped2=torch.where(active,a,b)
    along_a=torch.lerp(a[:,None],swapped1[:,None],param[:,:,None])
    along_b=torch.lerp(swapped2[:,None],b[:,None],param[:,:,None])
    corners=torch.cat((torch.stack((a,b,swapped1,swapped2),1),along_a,along_b),1)
    scores=iou(corners,t[:,None])
    # Crossings outside the segment are already represented by its endpoints.
    inside=(param>0)&(param<1)
    usable=torch.cat((torch.ones((len(a),4),device=t.device,dtype=torch.bool),inside,inside),1)
    scores=scores.masked_fill(~usable,-1.)
    val,idx=scores.max(1)
    pick=lambda v,j:v.gather(1,j[:,None,None].expand(-1,1,4))[:,0]
    source=scores[:,:2].argmax(1)
    mixed=scores[:,:4].argmax(1)
    w=torch.stack((torch.zeros_like(param[:,0]),torch.ones_like(param[:,0])),1)
    blend=torch.cat((w,w.flip(1),param,param),1).gather(1,idx[:,None])[:,0]
    return dict(box=pick(corners,idx),index=idx,coefficient=blend,overlap=val,
                whole=pick(corners,source),whole_iou=scores[:,:2].amax(1),
                switched=pick(corners,mixed),switched_iou=scores[:,:4].amax(1),
                a_iou=scores[:,0],b_iou=scores[:,1])
