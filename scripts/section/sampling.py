"""Extract native-label cross sections on the input patches of unmodified convolutions. Training images only."""
from scripts.subspace.sample import sample_set,read_images
from scripts.retention.observe import setup
from models.section.filters import torch,eligible,weight_and_scale,MODES
from torch.nn import functional as F

SLOTS=(.25,.50,.75)
HALVES=(-.5,0.,.5)


def grid(gt,thin):
    """Return a (batch, boxes*3, 3, xy) grid in image-normalized coordinates."""
    assert gt.shape[:2]==thin.shape
    base=gt[:,:,1:3]
    size=gt[:,:,3:]
    assert (size[thin]>0).all()
    offsets=torch.cartesian_prod(gt.new_tensor(SLOTS)-.5,gt.new_tensor(HALVES))
    # The first coordinate is along the long axis. The second is transverse.
    uv=torch.where((size[:,:,0]>=size[:,:,1])[:,:,None,None],offsets[None,None],offsets.flip(-1)[None,None])
    pos=base[:,:,None]+size[:,:,None]*uv
    pos=pos.reshape(len(gt),-1,3,2)
    return (pos/320.-1.).contiguous(),thin.repeat_interleave(3,dim=1)


def patches(x,stride):
    b,c,h,w=x.shape
    assert h%stride==w%stride==0
    hh,ww=h//stride,w//stride
    patch=F.unfold(x,kernel_size=3,padding=1,stride=stride).reshape(b,9*c,hh,ww)
    return patch


def cross(patch,position,keep):
    b,k,h,w=patch.shape
    assert k%9==0
    if not keep.any():
        return patch.new_zeros((k//9,9,0))
    sampled=F.grid_sample(patch,position,mode="bilinear",align_corners=False,padding_mode="border")
    transverse=sampled[:,:,:,1]-.5*(sampled[:,:,:,0]+sampled[:,:,:,2])
    return transverse.transpose(1,2)[keep].reshape(-1,k//9,9).permute(1,2,0).contiguous()


@torch.inference_mode()
def gather(model,ds,part,compare=None,batch=4):
    dev=next(model.parameters()).device
    assert not model.training and dev.type=="cuda"
    layers=eligible(model)
    totals={}
    for k,m in layers.items():
        a=m.conv.in_channels
        totals[k]=dict(full=torch.zeros((a,9,9),device=dev,dtype=torch.float64),
                       across=torch.zeros((a,9,9),device=dev,dtype=torch.float64),
                       full_n=0,across_n=0)
    changes={}
    actual={}
    if compare:
        for k,m in layers.items():
            w,sd=weight_and_scale(m)
            # Stack teacher response and two errors for the same source feature map.
            bundle=[w,*[(w-compare[v][k]["estimate"]) for v in MODES]]
            changes[k]=torch.cat([(x/sd[None,:,None]).permute(1,0,2).flatten(1) for x in bundle]).float().to(dev)
            actual[k]=dict(full=torch.zeros(3,device=dev,dtype=torch.float64),across=torch.zeros(3,device=dev,dtype=torch.float64))
    def visit(k):
        def fn(m,args):
            x=args[0]
            a=m.conv.in_channels
            stride=m.conv.stride[0]
            field=patches(x,stride)
            d=cross(field,pos,keep)
            z=field.permute(1,0,2,3).reshape(a,9,-1)
            t=totals[k]
            for g,r in (("full",z),("across",d)):
                t[g+"_n"]+=r.shape[-1]
                if not r.shape[-1]:
                    continue
                t[g].add_(r@r.transpose(1,2))
                if compare:
                    all_planes=(changes[k]@r.reshape(9*a,-1)).reshape(3,-1)
                    actual[k][g].add_((all_planes*all_planes).sum(1,dtype=torch.float64))
        return fn
    hooks=[m.register_forward_pre_hook(visit(k)) for k,m in layers.items()]
    num=n_boxes=0
    try:
        for xx,gt,thin in read_images(ds,part,batch):
            pos,keep=grid(gt.to(dev),thin.to(dev))
            num+=int(thin.sum())
            n_boxes+=int((gt[:,:,3]>0).sum())
            model(xx.to(dev))
    finally:
        for h in hooks:
            h.remove()
    data={}
    for k,record in totals.items():
        assert record["across_n"]==3*num and record["full_n"]%len(part)==0
        data[k]={g:(record[g]/record[g+"_n"]).cpu() for g in ("full","across")}
        data[k].update(n_full=record["full_n"],n_across=record["across_n"])
        if compare:
            for g in ("full","across"):
                data[k]["joint_"+g]=actual[k][g].cpu()
                assert actual[k][g][0]>0
    assert n_boxes>=num>0
    return data,dict(images=len(part),truth=n_boxes,slender=num,sections=num*3)


def validate_geometry():
    # Independent stencil check with a vertical ridge and a horizontal valley.
    assert len(SLOTS)==len(HALVES)==3
    torch.set_num_threads(1)
    x=torch.zeros((2,1,20,20))
    x[0,:,:,9:11]=1.
    x[1,:,9:11,:]=-1.
    gt=torch.tensor([[[1.,320.,320.,128.,544.]],[[1.,320.,320.,544.,128.]]])
    pos,mask=grid(gt,torch.ones(2,1,dtype=torch.bool))
    v=cross(patches(x,1),pos,mask)
    assert v.shape==(1,9,6)
    # The 128px short side spans four grid units. Both flanks are outside the two-cell stripe.
    torch.testing.assert_close(v[0,4],torch.tensor([1.,1.,1.,-1.,-1.,-1.]),atol=3.e-6,rtol=0.)
    torch.testing.assert_close(v[0,:,0].reshape(3,3),-v[0,:,3].reshape(3,3).T,atol=3.e-6,rtol=0.)
    # On a linear ramp the center-minus-flanks difference is exactly zero in the interior.
    slope=torch.arange(20).float()
    ramp=(slope[None,None,:,None]+1.5*slope[None,None,None,:]).expand(2,-1,-1,-1)
    assert cross(patches(ramp,1),pos,mask).abs().max()<1.e-4
    for stride in (1,2):
        a=torch.rand((2,3,20,20))
        kernel=torch.randn((5,3,3,3))
        expected=F.conv2d(a,kernel,None,stride,1)
        got=torch.einsum("ok,bkhw->bohw",kernel.flatten(1),patches(a,stride))
        torch.testing.assert_close(got,expected)
    print("Cross sections, cancellation, signs and conv patch coordinates verified.")
