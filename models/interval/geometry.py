"""A short-axis joint score from two conditional overlaps with one shared long-axis reference."""
import torch


def lengths(pred,truth,axis='short'):
    """Use the specified ground-truth axis for both predictions and targets. Coordinates are xyxy, not rounded."""
    a,b=truth[...,2:]-truth[...,:2],pred[...,2:]-pred[...,:2]
    assert axis in ("short","along")
    select=a[...,0]<a[...,1]
    if axis=="along":
        select=~select
    short=lambda u:torch.where(select,u[...,0],u[...,1])
    along=lambda u:torch.where(select,u[...,1],u[...,0])
    shift=short(((pred[...,:2]-truth[...,:2])+(pred[...,2:]-truth[...,2:]))*.5)
    common=along((torch.minimum(pred[...,2:],truth[...,2:])-torch.maximum(pred[...,:2],truth[...,:2])).clamp_min(0))
    return short(a),along(a),short(b),along(b),shift,common


def joint(pred,truth,axis='short'):
    """J = IoU(width-only)*IoU(center-only)/IoU(perfect transverse match); no 0/0 at zero common length."""
    s,l,w,h,delta,k=lengths(pred,truth,axis)
    # Exact positive-length ratios except for degenerate or machine-underflow inputs.
    overlap=k*torch.minimum(s,w)
    extent=overlap/(s*l+w*h-overlap).clamp_min(1.e-12)
    x=(1-delta.abs()/s.clamp_min(1.e-12)).clamp_min(0.)
    location=x*(l+h-k)/(l+h-k*x).clamp_min(1.e-12)
    return (extent*location).unsqueeze(-1)


def score(pred,truth,mode="short"):
    """Keep the original CIoU distance and aspect terms on every position, including elongated boxes."""
    from ultralytics.utils.metrics import bbox_iou
    raw=bbox_iou(pred,truth,xywh=False,CIoU=True)
    if mode=="none":
        return raw
    assert mode in ("short","along")
    size=truth[...,2:]-truth[...,:2]
    thin=size.amax(-1,keepdim=True)>=4*size.amin(-1,keepdim=True)
    ordinary=bbox_iou(pred,truth,xywh=False)
    new=joint(pred,truth,mode)
    return torch.where(thin,new+(raw-ordinary),raw)
