"""Paired diagnostics on actual full-width training assignments and matched training candidates."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from models.regression import map_distances
from models.interval.geometry import joint,lengths,score
from scripts.interval.seal import LOCK,REPORT,EPOCHS,DATA,SEEDS,digest,logs,proposal,inspect
from scripts.visibility.statistics import save,table
from scripts.trace_train import COLUMNS
from ultralytics.utils.loss import DFLoss
from ultralytics.utils.metrics import bbox_iou
from scripts.dispersion.observe import readout

METHODS=("none","short","along")
GROUPS={"neu":("slender","inclusion","scratches"),"gc10":("slender","welding_line","outside_weld")}
LABELS={"neu":{"inclusion":2,"scratches":5},"gc10":{"welding_line":9}}


def subsets(ds,cls):
    for group in GROUPS[ds]:
        if group=="slender":
            yield group,np.ones(len(cls),dtype=bool)
        elif group=="outside_weld":
            yield group,(cls!="welding_line" if cls.dtype.kind in "US" else cls!=9)
        else:
            yield group,(cls==group if cls.dtype.kind in "US" else cls==LABELS[ds][group])


def weighted(x,weight):
    assert np.isfinite(x).all() and (weight>=0).all()
    return float(np.average(x,weights=weight))


def direct(a,b):
    span=(torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp_min(0)
    i=span.prod(1)
    area=lambda u:(u[:,2:]-u[:,:2]).prod(1)
    return i/(area(a)+area(b)-i)


def explicit(pred,t,axis):
    # Build actual counterfactual corners, without using lengths() or the simplified expression.
    g=t[:,2:]-t[:,:2]
    c=(t[:,2:]+t[:,:2])/2
    v=(pred[:,2:]+pred[:,:2])/2
    w=pred[:,2:]-pred[:,:2]
    choose=(g[:,0]<g[:,1]).unsqueeze(1)
    sel=torch.cat([choose,~choose],1).repeat(1,2)
    if axis=="along":
        sel=~sel
    box=lambda x,y:torch.where(sel,torch.cat([x-y/2,x+y/2],1),pred)
    b=direct(box(c,g),t)
    out=direct(box(v,g),t)*direct(box(c,w),t)
    return out/b.clamp_min(1.e-15)


def test():
    rng=torch.Generator().manual_seed(20261218)
    g=torch.rand(4096,4,dtype=torch.float64,generator=rng)
    g[:,2:]=g[:,:2]+g[:,2:]*20+.05
    p=torch.rand(4096,4,dtype=torch.float64,generator=rng)
    p[:,2:]=p[:,:2]+p[:,2:]*24+.05
    p[:2048,0:2]+=25
    p[:2048,2:]+=25
    errors=[float((joint(p,g,m)[:,0]-explicit(p,g,m)).abs().max()) for m in ("short","along")]
    assert max(errors)<1e-10
    assert torch.allclose(joint(g,g),torch.ones_like(g[:,:1]),rtol=0,atol=1e-12)
    assert torch.equal(joint(p,g),joint(p[:,[1,0,3,2]],g[:,[1,0,3,2]]))
    assert torch.allclose(joint(10*p+53,10*g+53),joint(p,g),atol=1.e-12,rtol=0)
    assert torch.autograd.gradcheck(lambda a:joint(a,g[-6:]),(p[-6:].requires_grad_(),))
    return errors


def measure_coord(ds,s,e):
    path=logs(ds,s,e)
    with np.load(path,allow_pickle=False) as z:
        assert tuple(z["columns"])==COLUMNS and int(z["epoch"])==e
        a=z["rows"].astype(float)
    # The stored coordinates are distances from the same anchor, prior to target clipping.
    x=a[a[:,4]>0]
    cls=x[:,3].astype(int)
    wt=x[:,4]
    f=np.array([-1,-1,1,1])
    gt=torch.tensor(x[:,7:11]*f)
    pred=torch.tensor(x[:,11:15]*f,requires_grad=True)
    width,ht,pw,ph,off,k=lengths(pred,gt)
    assert torch.all(width>0) and torch.all(pw>0)
    g=gt[:,2:]-gt[:,:2]
    side=(g[:,0]>=g[:,1]).long()
    row=torch.arange(len(pred))
    c=off/width
    t=pw/width
    ux=c.abs()
    # Always classify equal endpoints as kinks. Avoid comparisons of independently rounded ratios.
    left=(pred-gt)[row,side]
    right=(pred-gt)[row,side+2]
    contained=left*right<0
    overlap=torch.minimum(pred[row,side+2],gt[row,side+2])-torch.maximum(pred[row,side],gt[row,side])
    free=(left*right>0)&(overlap>0)
    kink=(left==0)|(right==0)
    shape=(ht>=4*width).detach().numpy()
    predicted=(torch.maximum(ph,pw)>=4*torch.minimum(ph,pw)).detach().numpy()
    # Under partial overlap, dIoU/dt does not depend on the direction of width error.
    original=direct(pred,gt)
    def derivatives(loss):
        val=torch.autograd.grad(loss.sum(),pred,retain_graph=True)[0]
        left=val[row,side]
        right=val[row,side+2]
        return (left+right)*width,(right-left)*width/2
    ca,wa=derivatives(original)
    expect=k*((ht-ph)/2+ph*ux)/(ht+t*ph-k*((1+t)/2-ux)).square()
    flat_error=float(ca[contained].detach().abs().max())
    part_error=float((expect[free]-wa[free]).detach().abs().max())
    assert max(flat_error,part_error)<1.e-9,(ds,s,e,flat_error,part_error)
    tc,tw=derivatives(joint(pred,gt))
    test=(k>0)&(ux<1)&(ht>=4*width)&(c!=0)&(t!=1)
    assert torch.all(tc[test]*c[test]<0) and torch.all(tw[test]*(t[test]-1)<0)
    errors=[float((joint(pred,gt,m)[:,0]-explicit(pred,gt,m)).abs().max().detach()) for m in ("short","along")]
    assert max(errors)<1e-9
    values={"short_log":t.log(),"long_log":(ph/ht).log(),"over":t>1,
        "contained":contained,"equal_endpoint":kink,"partial":free,"center":ux,"width":(t-1).abs(),
        "outside":ux>=1,"harmful_iou":(t-1)*wa>0,"outward":(wa>0)&(t>1)}
    for m in METHODS:
        sc=score(pred,gt,m)
        dc,dw=derivatives(1-sc)
        values.update({m+"_width_wrong":(dw*(t-1)<0),m+"_width_flat":(dw==0)&(t!=1),
            m+"_center_wrong":dc*c<0,m+"_both":(dc*c>0)&(dw*(t-1)>0),m+"_nested_abs":dc.abs()*contained})
    w={k:v.detach().numpy().astype(float) for k,v in values.items()}
    rows=[]
    for group,include in subsets(ds,cls):
        use=include&shape
        z=include&predicted
        xsel=(~shape)&include&predicted
        ysel=shape&include&(~predicted)
        record=dict(dataset=ds,seed=s,epoch=e,group=group,cells=int(use.sum()),weight=float(wt[use].sum()),
              predicted_cells=int(z.sum()),pred_log=weighted(w["short_log"][z],wt[z]),
              pred_only=weighted(w["short_log"][xsel],wt[xsel]) if xsel.any() else None,
              gt_only=weighted(w["short_log"][ysel],wt[ysel]) if ysel.any() else None,
              max_contained=flat_error,max_partial=part_error,max_construct=max(errors))
        record.update({k:weighted(v[use],wt[use]) for k,v in w.items()})
        nested=(use&contained.detach().numpy())
        for m in METHODS:
            record[m+"_nested_abs"]=weighted(w[m+"_nested_abs"][nested],wt[nested])
        rows.append(record)
    return rows


def candidate_data(ds,s):
    with np.load(proposal(ds,s),allow_pickle=False) as a:
        rec,idx,gt,cell,prob,z,boxes,ious=[a[k] for k in ("records","labels","gt","cell","prob","logit","boxes","true_iou")]
    _,_,decoded,step=readout(cell,z)
    discrepancy=float(np.abs(decoded-boxes).max())
    assert discrepancy<.003 and (ious>=.50).all()
    local=cell-np.where(step==8,0,np.where(step==16,6400,8000))
    xy=np.stack([local%(640//step),local//(640//step)],1)+.5
    p=gt[idx].astype(float)/step[:,None]
    sides=np.column_stack([xy-p[:,:2],p[:,2:]-xy])
    valid=(sides>0).all(1)&(prob>=.25)&(rec[idx,4]=="1")&(ious>=.5)
    return rec,idx,gt,cell,prob,z,boxes,step,xy,p,sides,valid,discrepancy


def direction(ds,s):
    rec,idx,gt,cell,prob,logit,b,step,xy,p,sides,valid,err=candidate_data(ds,s)
    who=idx[valid]
    z=torch.tensor(logit[valid],dtype=torch.float64,requires_grad=True)
    anchor=torch.tensor(xy[valid])
    truth=torch.tensor(p[valid])
    step=torch.tensor(step[valid])[:,None]
    offsets=torch.tensor(sides[valid])
    m=z.reshape(-1,4,16).softmax(-1)@torch.arange(16,dtype=torch.float64)
    dist=torch.where(step==16,map_distances(m,"span",inverse=True),m)
    pred=torch.cat([anchor-dist[:,:2],anchor+dist[:,2:]],1)
    assert torch.max(abs(pred.detach()*step-torch.tensor(b[valid])))<.003
    target=torch.where(step==16,map_distances(offsets,"span",inverse=False),offsets)
    dfl=DFLoss(16)(z.reshape(-1,16),target.clone())[:,0]
    f=target.clamp(0,14.99)
    left=f.long()
    lp=z.reshape(-1,4,16).log_softmax(-1)
    gather=lambda ii:lp.gather(-1,ii.unsqueeze(-1)).squeeze(-1)
    reference=-((1-(f-left))*gather(left)+(f-left)*gather(left+1)).mean(-1)
    torch.testing.assert_close(dfl,reference,rtol=1e-12,atol=1e-12)
    width,ht,pw,ph,off,k=lengths(pred,truth)
    # The fixed raw annotation selects the objects. Like the real criterion, geometry is tested in input units.
    shape=(ht>=4*width)
    ce=(off/width).abs()
    we=(pw/width-1).abs()
    gradient=lambda y:torch.autograd.grad(y.sum(),z,retain_graph=True)[0]
    gc,gw=gradient(ce),gradient(we)
    values=dict(center=ce,width=we,matched_shape=shape,exact=((ce==0)|(we==0)))
    for mode in METHODS:
        box=1-score(pred,truth,mode).squeeze(1)
        loss=7.5*box+1.5*dfl
        gl=gradient(loss)
        assert torch.isfinite(gl).all()
        center=(gl*gc).sum(-1)
        extent=(gl*gw).sum(-1)
        # Increase z by -epsilon*gl. First-order error reduction is epsilon*g(error) dot gl.
        both=(center>0)&(extent>0)
        vec=gradient(ce.square()+.25*we.square())
        denom=gl.norm(dim=1)*vec.norm(dim=1)
        cosine=(gl*vec).sum(1)/denom.clamp_min(1.e-20)
        values.update({mode+"_both":both,mode+"_center":center>0,mode+"_width":extent>0,
                       mode+"_cos":cosine,mode+"_edge":cosine>0})
    for mode in ("short","along"):
        values[mode+"_rescued"]=values[mode+"_both"]&(~values["none_both"])
        values[mode+"_lost"]=values["none_both"]&(~values[mode+"_both"])
    count=np.bincount(who,minlength=len(rec))
    averaged={name:np.bincount(who,weights=val.detach().numpy().astype(float),minlength=len(rec))/np.maximum(count,1)
              for name,val in values.items()}
    return rec,count,averaged,err


def remeasure(ds):
    items=[direction(ds,s) for s in SEEDS]
    ref=items[0][0]
    assert all(np.array_equal(item[0],ref) for item in items)
    n=np.stack([v[1] for v in items])
    fine=(ref[:,4]=="1")&(n>0).all(0)
    data={k:np.stack([v[2][k] for v in items]) for k in items[0][2]}
    records=[]
    for i in np.flatnonzero(fine):
        for j,s in enumerate(SEEDS):
            records.append(dict(dataset=ds,seed=s,image=ref[i,0],number=int(ref[i,2]),source=ref[i,1],cls=ref[i,3],
                                count=int(n[j,i]),**{k:float(v[j,i]) for k,v in data.items()}))
    summary=[]
    for group,flag in subsets(ds,ref[:,3]):
        keep=flag&fine
        ids,inv=np.unique(ref[keep,1],return_inverse=True)
        inv=inv.ravel()
        sizes=np.bincount(inv)
        value=lambda x:np.bincount(inv,weights=x)/sizes
        units=lambda v:np.stack([value(row[keep]) for row in v])
        z={k:units(v) for k,v in data.items()}
        d=z["short_both"]-z["none_both"]
        rng=np.random.default_rng(20261218)
        sel=rng.integers(len(ids),size=(5000,len(ids)))
        ci=np.percentile(d.mean(0)[sel].mean(1),[2.5,97.5])
        assert np.max(abs(z["short_rescued"]-z["short_lost"]-d))<1.e-12
        a=dict(dataset=ds,group=group,gt=int((flag&(ref[:,4]=="1")).sum()),retained=int(keep.sum()),
               sources=len(ids),cells=int(n[:,keep].sum()),maximum_error=max(t[-1] for t in items),
               delta=float(d.mean()),lo=float(ci[0]),hi=float(ci[1]),
               **{f"seed{s}":float(d[j].mean()) for j,s in enumerate(SEEDS)})
        a.update({k:float(v.mean()) for k,v in z.items()})
        summary.append(a)
    return records,summary


def descriptive(ds):
    # Equalize seeds and (within each seed) detections here; these are descriptive error moments only.
    block=[]
    for s in SEEDS:
        rec,idx,gt,cell,prob,z,b,step,xy,p,sides,valid,err=candidate_data(ds,s)
        all_moments=[]
        for i,t in enumerate(gt.astype(float)):
            x=b[(idx==i)&(prob>=.25)].astype(float)
            if len(x):
                det=direct(torch.tensor(x),torch.tensor(x[:1])).numpy()
                x=x[det>.70]
            if len(x)<2:
                all_moments.append(np.full((2,2,2),np.nan))
                continue
            w=t[2:]-t[:2]
            q=(x-t)/np.tile(w,2)
            u=np.stack([(q[:,2:]+q[:,:2])*.5,(q[:,2:]-q[:,:2])*.5],2)[:,np.argsort(w),:]
            all_moments.append(np.stack((u.mean(0),u.var(0))))
        block.append(all_moments)
    arr=np.array(block)
    good=(rec[:,4]=="1")&np.isfinite(arr[:,:,0,0,0]).all(0)
    rows=[]
    for group,flag in subsets(ds,rec[:,3]):
        use=flag&good
        mu,var=arr[:,use].transpose(2,0,1,3,4)
        for j,axis in enumerate(["short","long"]):
            total=(mu[:,:,j]**2+var[:,:,j]).mean((0,1)).sum()
            common=(mu[:,:,j].mean(0)**2).sum(1).mean()
            between=mu[:,:,j].var(0).sum(1).mean()
            within=var[:,:,j].sum(2).mean()
            assert abs(total-common-between-within)<1.e-12
            rows.append(dict(dataset=ds,group=group,axis=axis,n=int(use.sum()),rms=float(np.sqrt(total)),
               common=common/total,between=between/total,within=within/total,signed_width=2*mu[:,:,j,1].mean()))
    return rows


def report(rows,summary,moments,ok):
    header="两库两项方向读数均改善，可以进一步研究。" if ok else "未同时满足两库方向改善的预设，不启动这个几何方法的训练。"
    lines=["# 短轴中心与宽度的回归方向","",
        "**"+header+"** 这些是原训练数据上的局部导数，没有评估新模型的验证精度。","",
        "## 同一标注内的共同误差","",
        "下表用三种子之间均有至少两个竞争框的训练标注，候选先在每个种子内等权，再在种子间等权。把按真值短边归一的预测两端误差分解成中心与半宽误差，平方和与两端均方误差相等。共同项是每个真值的三种子平均误差平方，随后对真值平均。它允许不同标注的偏差符号不同。","",
        "| 库与细长组 | 保留标注 | 短边误差 RMS | 共同项 | 种子间 | 同种子内 | 平均宽度相对偏差 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in moments:
        if r["axis"]=="short":
            lines.append(f"| {r['dataset']} · {r['group']} | {r['n']} | {r['rms']:.2%} | {r['common']:.2%} | {r['between']:.2%} | {r['within']:.2%} | {r['signed_width']:+.2%} |")
    lines+=["","## 已分配位置中哪个方向出错","",
        "从原始回归损失输入记录还原 50、90、91、100 轮的正位置，按实际任务对齐质量加权，再对种子等权。原框损失为 CIoU，短轴替换和长轴替换都仅改变 IoU 项。宽度错向表示独立减小损失时，预测短边远离真值。表中百分数只计严格反向，梯度为零另记在原始表内。按预测选的列只做反事实诊断。","",
        "| 库与细长组 | 轮 | 正位置 | 短轴互含 | 原宽度错向 | 短轴替换 | 长轴替换 | 按真值分组的宽度对数差 ×100 | 按预测分组 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATA:
        for group in GROUPS[ds]:
            for e in EPOCHS:
                rr=[r for r in rows if (r["dataset"],r["group"],r["epoch"])==(ds,group,e)]
                assert len(rr)==3
                if group!="slender" and e!=100:
                    continue
                a=lambda k:float(np.mean([r[k] for r in rr]))
                lines.append(f"| {ds} · {group} | {e} | {sum(r['cells'] for r in rr):,} | {a('contained'):.2%} | {a('none_width_wrong'):.2%} | {a('short_width_wrong'):.2%} | {a('along_width_wrong'):.2%} | {100*a('short_log'):+.3f} | {100*a('pred_log'):+.3f} |")
    lines+=["","## 经过实际距离解码和 DFL 后","",
        "第二个分母为已有训练图的几何合格候选，非原分配记录。依照原始长短比、同类、IoU、分数与锚点规则，取各次都有候选的标注。最小步的 64 维 logit 方向须同时严格减小短向中心与宽度误差。按来源等权。原方向是 CIoU 加 DFL，另两项只替换一条轴的重叠。最后一列为短轴替换减原方向，来源配对 5,000 次。","",
        "| 库与细长组 | 保留 / 总数 | 来源 | 候选次 | 原双分量下降 | 短轴替换 | 长轴替换 | 变化与 95% 区间，pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['dataset']} · {r['group']} | {r['retained']} / {r['gt']} | {r['sources']} | {r['cells']:,} | {r['none_both']:.2%} | {r['short_both']:.2%} | {r['along_both']:.2%} | {100*r['delta']:+.3f} [{100*r['lo']:+.3f}, {100*r['hi']:+.3f}] |")
    lines+=["","绝对误差两个分量同时下降的比例和归一化边缘平方误差的下降比例可能不同。单独看方向无法反映步长、参数耦合、分配变化、同一图像上的误报与未入选目标。额外输出各分量和合成误差方向，不改变预设条件。","",
      "[预设](梯度检查预设.md) · [训练格点](assignment.csv) · [原始候选汇总](chain.csv) · [逐标注](chain_targets.csv) · [误差分量](moments.csv) · [计算实现](../../scripts/interval/diagnose.py)",""]
    return "\n".join(lines)


def run(mode):
    torch.set_num_threads(1)
    inspect()
    errors=test()
    if mode=="unit":
        print("4096 real-valued corner identities, autograd, symmetry and invariants:",errors)
        return
    all_rows,records,summary,moments=[],[],[],[]
    for ds in DATA:
        for s in SEEDS:
            for e in EPOCHS:
                all_rows+=measure_coord(ds,s,e)
        items,values=remeasure(ds)
        records.extend(items)
        summary.extend(values)
        moments.extend(descriptive(ds))
    reads={}
    for ds in DATA:
        a=[r for r in all_rows if r["dataset"]==ds and r["group"]=="slender" and r["epoch"]==100]
        r,=[r for r in summary if r["dataset"]==ds and r["group"]=="slender"]
        reads[ds]=dict(less_wrong=float(np.mean([z["none_width_wrong"]-z["short_width_wrong"] for z in a])),
                        change_both=r["delta"],ci=[r["lo"],r["hi"]])
    ok=all(r["less_wrong"]>0 and r["change_both"]>0 for r in reads.values())
    verify=mode=="verify"
    out=dict(protocol=digest(LOCK),analysis=digest(Path(__file__)),unit=errors,eligible=ok,values=reads)
    for file,items in [("assignment",all_rows),("chain_targets",records),("chain",summary),("moments",moments)]:
        table(file+".csv",items,verify,folder=REPORT)
    save(REPORT/"signal.json",(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode(),verify)
    save(REPORT/"梯度方向.md",report(all_rows,summary,moments,ok).encode(),verify)
    print("Development-only signal eligibility",ok,reads)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("unit","write","verify"))
    run(p.parse_args().mode)
