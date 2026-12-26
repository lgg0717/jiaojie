"""Capture side-coordinate sensitivity from the training split only. No gradient/weight updates."""
from pathlib import Path
import math
from scripts.edge_init import batches,ROOT,torch,cv2,np
from models.subspace.operators import scalars,eligible
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import TaskAlignedAssigner,make_anchors


def sample_set(ds):
    pieces=batches(ds)
    assert len(pieces[0])==192 and len(pieces[1])==64
    assert {f.name for f,_,_ in pieces[0]}.isdisjoint(f.name for f,_,_ in pieces[1])
    return pieces


def read_images(ds,part,batch=4):
    for start in range(0,len(part),batch):
        images,targets,groups=[],[],[]
        for path,_,_ in part[start:start+batch]:
            assert path.parent.resolve()==ROOT/"data"/ds/"images/train"
            image=cv2.imread(str(path),cv2.IMREAD_COLOR)
            h0,w0=image.shape[:2]
            assert (w0,h0)==dict(neu=(200,200),gc10=(2048,1000))[ds]
            h=math.ceil(640*h0/w0)
            top=(640-h)//2
            pixels=np.full((640,640,3),114,np.uint8)
            pixels[top:top+h]=cv2.resize(image,(640,h),interpolation=cv2.INTER_LINEAR)[:,:,::-1]
            images.append(pixels)
            p=path.parents[2]/"labels/train"/(path.stem+".txt")
            box=np.fromstring(p.read_text("utf-8-sig"),sep=" ").reshape(-1,5) if p.exists() else np.zeros((0,5))
            _,keep=np.unique(box.astype(np.float32),axis=0,return_index=True)
            if len(keep)!=len(box):
                box=box[keep]
            dim=box[:,3:]*[w0,h0]
            thin=dim.max(1)>=4*dim.min(1)
            groups.append(torch.as_tensor(thin))
            targets.append(torch.tensor(box*[1,640,h,640,h]+[0,0,top,0,0],dtype=torch.float32))
        x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().float().div_(255.)
        yield x,torch.nn.utils.rnn.pad_sequence(targets,batch_first=True),torch.nn.utils.rnn.pad_sequence(groups,batch_first=True)


@torch.no_grad()
def matches(predictions,gt,thin):
    """The same positive assignment and quality as used in the existing FP32 replay."""
    pred,raw=predictions
    stride=[8,16,32]
    xy,steps=make_anchors(raw["feats"],stride)
    b=xywh2xyxy(gt[:,:,1:])
    target_class=gt[:,:,:1]
    cand=xywh2xyxy(pred[:,:4].transpose(1,2))
    assigner=TaskAlignedAssigner(topk=10,num_classes=pred.shape[1]-4,alpha=.5,beta=6,stride=stride)
    _,target,prob,fg,idx=assigner(pred[:,4:].transpose(1,2),cand,xy*steps,
                                    target_class,b,b.sum(-1,keepdim=True)>0)
    assert pred.shape[2]==8400
    q=prob.sum(-1)
    i,j=torch.where(fg&(q>0))
    g=idx[i,j].long()
    w=q[i,j]
    den=torch.zeros_like(thin,dtype=w.dtype)
    den.index_put_((i,g),w,accumulate=True)
    w=w/den[i,g]
    dims=gt[i,g,3:]
    assert (dims>0).all() and w.isfinite().all()
    use=thin[i,g]
    assert abs(float(w.sum())-(den>0).sum().item())<.001
    return dict(image=i,cell=j,gt=g,box=b[i,g],width=dims,q=w,thin=use,cat=gt[i,g,0].long(),
                thin_gt=int(thin.sum()),matched_gt=int((thin&(den>0)).sum()),all_gt=int((gt[:,:,3]>0).sum()))


def side_vector(pred,links,rng,isotropic=False):
    active=links["thin"]
    i,j=links["image"][active],links["cell"][active]
    boxes=xywh2xyxy(pred[:,:4].transpose(1,2)[i,j])
    # One Rademacher probe estimates a sum of outer products, with separate signs for each side.
    signs=torch.randint(low=0,high=2,size=boxes.shape,generator=rng,dtype=torch.int64).float().mul_(2).sub_(1)
    size=links["width"][active].repeat(1,2)
    if isotropic:
        # Same selected targets, locations, quality weights and probe signs. A common side
        # scale removes axis preference while preserving the product of the two lengths.
        size=size[:,:2].prod(1,keepdim=True).sqrt()
    normalized=(boxes-links["box"][active])/size
    return (signs*normalized*links["q"][active,None].sqrt()).sum()


def moment(tensor):
    # Batch matrix multiplication in FP32, then a double-precision sum over frames and batches.
    a=tensor.detach().flatten(2)
    return torch.bmm(a,a.transpose(1,2)).double().sum(0).cpu()


def collect(model,part,ds,isotropic=False):
    assert not model.training and next(model.parameters()).device.type=="cpu"
    layers=eligible(model)
    captures={}
    stats={k:dict(cov=0.,gram=0.,count=0) for k in layers}
    rng=torch.Generator().manual_seed(20261217)
    totals=dict(images=0,thin_gt=0,matched_gt=0,all_gt=0,positions=0)
    handles=[]
    for k,block in layers.items():
        def save(module,args,out,key=k):
            assert key not in captures
            captures[key]=out
        handles.append(block.conv.register_forward_hook(save))
    try:
        for x,truth,thin in read_images(ds,part):
            captures.clear()
            out=model(x.requires_grad_(True))
            assert layers.keys()==captures.keys()
            links=matches(out,truth,thin)
            loss=side_vector(out[0],links,rng,isotropic=isotropic)
            gradients=torch.autograd.grad(loss,tuple(captures.values()),allow_unused=False)
            with torch.no_grad():
                for (k,y),dy in zip(captures.items(),gradients):
                    block=layers[k]
                    mu,sigma=scalars(block)
                    mu=mu.float().reshape(1,-1,1,1)
                    sigma=sigma.float().reshape(1,-1,1,1)
                    stats[k]["cov"]+=moment((y-mu)/sigma)
                    stats[k]["gram"]+=moment(dy*sigma)
                    stats[k]["count"]+=int(x.shape[0]*y.shape[2]*y.shape[3])
                    stats[k]["hw"]=tuple(y.shape[2:])
                totals["images"]+=len(x)
                totals["positions"]+=int(links["thin"].sum())
                for k in ("thin_gt","matched_gt","all_gt"):
                    totals[k]+=links[k]
            del out,gradients,loss
    finally:
        for h in handles:
            h.remove()
    for v in stats.values():
        for key in ("cov","gram"):
            v[key]=(v[key]+v[key].T)*(.5/v["count"])
            assert v[key].isfinite().all() and v[key].trace()>=0
        assert v["cov"].trace()>0
    assert totals["images"]==len(part) and totals["matched_gt"]>0
    return stats,totals


@torch.inference_mode()
def replay(original,compiled,part,ds):
    """Fixed-location perturbations on disjoint training images, without NMS or AP."""
    rows=[]
    for x,gt,thin in read_images(ds,part):
        full=original(x)
        m=matches(full,gt,thin)
        ref=full[0]
        i,j=m["image"],m["cell"]
        base=ref.transpose(1,2)[i,j]
        boxes=xywh2xyxy(base[:,:4])
        dims=m["width"]
        short=dims.argmin(1)
        for mode,network in compiled.items():
            cur=network(x)[0].transpose(1,2)[i,j]
            mask=xywh2xyxy(cur[:,:4])
            assert cur.isfinite().all()
            movement=(mask-boxes).abs()
            displacement=(movement[:,:2]+movement[:,2:])/(2*dims)
            s=displacement[torch.arange(len(dims)),short]
            l=displacement[torch.arange(len(dims)),1-short]
            cls=(cur[:,4:]-base[:,4:])[torch.arange(len(dims)),m["cat"]].abs()
            for slot in range(len(x)):
                for name,active in (("thin",m["thin"]),("rest",~m["thin"])):
                    use=(i==slot)&active
                    if not use.any():
                        continue
                    w=m["q"][use]
                    rows.append(dict(mode=mode,group=name,n=int(round(float(w.sum()))),
                                     positions=int(use.sum()),short=float(w@s[use]),long=float(w@l[use]),
                                     cls=float(w@cls[use]),square=float(w@((movement[use]/dims[use].repeat(1,2)).square().mean(1)))))
    return rows


def totals(rows):
    res={}
    for mode in sorted({r["mode"] for r in rows}):
        res[mode]={}
        for g in ("thin","rest"):
            a=[r for r in rows if r["mode"]==mode and r["group"]==g]
            n=sum(r["n"] for r in a)
            res[mode][g]=dict(n=n,positions=sum(r["positions"] for r in a),**{
                field:sum(r[field] for r in a)/n for field in ("short","long","cls","square")})
    return res
