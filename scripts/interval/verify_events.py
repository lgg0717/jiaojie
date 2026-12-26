"""Recover training contributions from independent corner manipulations and check captured DFL inputs."""
import numpy as np
import torch
from models.interval.loss import FIELDS,SUMMARY
from ultralytics.utils.metrics import bbox_iou


def iou(p,t):
    i=(np.minimum(p[:,2:],t[:,2:])-np.maximum(p[:,:2],t[:,:2])).clip(0).prod(1)
    area=lambda a:(a[:,2:]-a[:,:2]).prod(1)
    return i/(area(p)+area(t)-i).clip(1.e-12)


def substitute(p,t,mode):
    assert mode in ("short","along")
    wh=t[:,2:]-t[:,:2]
    axis=(wh[:,0]>=wh[:,1]).astype(int)
    if mode=="along":
        axis=1-axis
    ix=np.arange(len(t))
    u=t[ix,axis]
    v=t[ix,axis+2]
    x=p[ix,axis]
    y=p[ix,axis+2]
    def corr(low,high):
        a=p.copy()
        a[ix,axis]=low
        a[ix,axis+2]=high
        return iou(a,t)
    b=corr(u,v)
    cw=corr((x+y+u-v)/2,(x+y+v-u)/2)
    wc=corr((u+v+x-y)/2,(u+v+y-x)/2)
    return cw*wc/b.clip(1.e-12)


def examine(trace,axis,loss):
    assert tuple(trace["columns"])==("batch",*FIELDS) and tuple(trace["batch_fields"])==SUMMARY
    a=trace["rows"]
    assert a.dtype==np.float32 and len(a)>0
    b=trace["batches"].astype(float)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    item,cell,stride,cls,q=a[:,1:6].T
    t,p=a[:,6:10],a[:,10:14]
    old,new,ci,ax,ay=a[:,14:].astype(float).T
    batch=a[:,0].astype(int)
    den,base,delta,box,dfl,fg,n,mass,bf=b.T
    assert np.all(a[:,0]==batch) and (batch>=0).all() and (batch<len(b)).all()
    assert np.all((item>=0)&(item<16)) and np.all(q>0) and np.min(dfl)>=0
    assert np.array_equal(n,np.bincount(batch,minlength=len(b))) and np.all(fg>=n)
    assert np.array_equal(den,np.maximum(1,mass)) and np.isin(bf,[0,1]).all()
    ins=np.where(stride==8,0,np.where(stride==16,6400,8000))
    assert np.all(cell==ins+np.floor(ay)*(640//stride)+np.floor(ax))
    assert len(np.unique((batch*16+item)*8400+cell))==len(a)
    wh=t[:,2:]-t[:,:2]
    assert np.all(wh.max(1)>=4*wh.min(1)) and np.all(wh>0)
    gap=[]
    for kind in (0,1):
        take=bf[batch]==kind
        if not take.any():
            continue
        v=torch.from_numpy(p[take])
        if kind==1:
            v=v.bfloat16()
            assert np.array_equal(v.float().numpy(),p[take])
        target=torch.from_numpy(t[take])
        for x,c in ((old,False),(ci,True)):
            calc=bbox_iou(v,target,xywh=False,CIoU=c).float().numpy().ravel()
            gap.append(abs(calc-x[take]).max())
    ft,fp=t.astype(float),p.astype(float)
    reference=substitute(fp,ft,axis) if axis!="none" else old
    assert np.max(abs(new-reference))<1.e-5
    gap.append(np.max(abs(new-reference)))
    contrib=q.astype(float)*(old-new)
    chain=np.bincount(batch,weights=contrib,minlength=len(b))/den
    gap.extend([np.max(abs(chain-delta)),np.max(abs(base+delta-box))])
    assert max(gap)<1.e-4,gap
    if axis=="none":
        assert np.array_equal(old,new) and not delta.any()
    # Captured logits are for the first batch with elongated GTs. Recover those same predictions before clipping.
    selected=batch==int(trace["sample_batch"])
    raw=trace["sample"].astype(float)
    assert raw.shape==(int(selected.sum()),64) and np.isfinite(raw).all() and len(raw)
    raw=raw.reshape(-1,4,16)
    prob=np.exp(raw-raw.max(2,keepdims=True))
    prob/=prob.sum(2,keepdims=True)
    v=prob@np.arange(16.)
    c=np.stack([ax[selected],ay[selected]],1)
    u=np.column_stack([c-ft[selected,:2],ft[selected,2:]-c])
    assert np.all(np.isfinite(u))
    def span(d,inverse,scale=stride[selected]):
        if loss=="base":
            return d
        assert loss=="span"
        size=d[:,:2]+d[:,2:]
        over=(size-np.maximum(4*size[:,::-1],15)).clip(0)
        factor=1+(2 if inverse else -2/3)*over/np.maximum(size,1)*(scale==16)[:,None]
        return d*np.tile(factor,(1,2))
    decoded=span(v,True)
    check=np.column_stack([c-decoded[:,:2],c+decoded[:,2:]])
    deviation=np.abs(check-fp[selected])
    precision=bf[int(trace["sample_batch"])]
    if precision:
        # BF16 projection and dist2bbox on stride-8 coordinates each round separately.
        # Bound against independent double-precision readout in feature units.
        assert deviation.max()<.50,deviation.max()
    else:
        assert deviation.max()<.0001,deviation.max()
    z=span(u,False).clip(0,14.99)
    left=z.astype(int)
    lp=-np.log(prob.clip(1.e-300))
    first=np.take_along_axis(lp,left[:,:,None],2)[:,:,0]
    second=np.take_along_axis(lp,(left+1)[:,:,None],2)[:,:,0]
    readout=first+(second-first)*(z-left)
    assert np.all(readout>=0)
    # First nonempty batch: include all original positions, including zero quality and non-elongated boxes.
    full=trace["full"].astype(float)
    sample_batch=int(trace["sample_batch"])
    assert full.shape==(int(fg[sample_batch]),70) and np.isfinite(full).all()
    assert abs(full[:,5].sum()-mass[sample_batch])<max(1.e-5,1.e-6*den[sample_batch])
    target=span(full[:,:4],False,full[:,4]).clip(0,14.99)
    l=target.astype(int)
    dd=full[:,6:].reshape(-1,4,16)
    dd=dd-dd.max(2,keepdims=True)
    left=np.take_along_axis(dd,l[:,:,None],2)[:,:,0]
    right=np.take_along_axis(dd,(l+1)[:,:,None],2)[:,:,0]
    values=np.log(np.exp(dd).sum(2))-(left*(l+1-target)+right*(target-l))
    ideal=float(values.mean(1)@full[:,5])/den[sample_batch]
    # CPU bfloat16 autocast keeps log_softmax in bfloat16. CUDA autocast normally promotes it.
    # Use the recorded dtype only. Never select the precision by closeness to the answer.
    low=int(trace["bf16_logp"])
    assert low in (0,1)
    if low:
        x=torch.from_numpy(full[:,6:]).bfloat16()
        assert np.array_equal(x.float().numpy(),full[:,6:])
        neg=-x.reshape(-1,16).log_softmax(dim=1).float().reshape(-1,4,16).numpy()
        values=np.take_along_axis(neg,l[:,:,None],2)[:,:,0]*(l+1-target)
        values+=np.take_along_axis(neg,(l+1)[:,:,None],2)[:,:,0]*(target-l)
    trial=float(values.mean(1)@full[:,5])/den[sample_batch]
    assert abs(trial-dfl[sample_batch])<1.e-5,(trial,dfl[sample_batch])
    gap.append(abs(trial-dfl[sample_batch]))
    return dict(bf16_logp=low,float_dfl_gap=float(abs(ideal-dfl[sample_batch])),cells=len(a),checked_dfl=len(full),active=int(np.sum(old!=new)),mass=float(q.astype(float).sum()),
           absolute=float(np.abs(contrib).sum()),weighted=float(contrib.sum()),before=float(base.sum()),
           after=float(box.sum()),dfl=float(dfl.sum()),replayed=len(raw),sample_dfl=float(readout.sum()/4),
           pixel_error_sum=float((deviation*stride[selected,None]).sum()),max_error=float(max(gap)))


def inspect(path,e,settings,a,files):
    assert settings["objective"]==a["objective"] and a["batches"]==a["sample_count"]//16
    file=path/f"coverage/interval{e:03d}.npz"
    files.append(file)
    with np.load(file,allow_pickle=False) as z:
        assert len(z["batches"])==a["batches"]
        return examine(z,a["objective"],settings["loss"])
