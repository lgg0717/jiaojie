"""Feature level orientation selectivity in a fixed cohort of train annotations."""
import io,csv,argparse
from models.cosection.detail import KINDS,LEVELS,detail
from scripts.cosection.sanity import verify,validate
from scripts.rim.extract import environment,checked,sample_set,read_images,xywh2xyxy
from scripts.rankstep.gradients import ROOT,RUNS,now,digest,serial,read,put,init,DATA,SEEDS
import numpy as np
import torch

WORK=RUNS/"cosection"
REPORT=ROOT/"reports/cosection"
LOCK=REPORT/"orientation_lock.json"

def inputs():
    docs=["scripts/cosection/"+t+".py"for t in ("__init__","sanity","observe")]
    docs+=["scripts/subspace/sample.py","scripts/rankstep/gradients.py","scripts/rim/extract.py",
        "scripts/continuity/parts.py","models/cosection/detail.py","models/cosection/__init__.py",
        "reports/cosection/共同差分推导.md","reports/cosection/训练图预设.md"]
    for ds in DATA:
        docs.append(f"runs/continuity/{ds}.npz")
        for s in SEEDS:
            docs.extend(f"runs/transverse/initial/tv_{ds}_ordinary_s{s}/"+k for k in ("initial.pt","summary.json"))
    return {k:digest(ROOT/k) for k in docs}

def area(gt,step):
    lo=np.arange(0,640,step).astype(float)
    h=(np.minimum(gt[:,2:,None],lo[None,None]+step)-np.maximum(gt[:,:2,None],lo[None,None])).clip(0)
    mass=h[:,1,:,None]*h[:,0,None,:]
    np.testing.assert_allclose(mass.sum((1,2)),(gt[:,2:]-gt[:,:2]).prod(1),atol=1.e-3,rtol=1.e-6)
    return mass

def route(ds,s):return WORK/f"{ds}_{s}.npz"

@torch.no_grad()
def capture(ds,s):
    assert inputs()==read(LOCK)["files"]
    if s!=42:assert read(REPORT/"orientation_42.json")["proceed"]
    assert not route(ds,s).exists()
    student,_,_,meta=init(ds,s)
    student=student.eval().requires_grad_(False)
    states={};handles=[]
    def listener(level):
        def grab(module,args):
            assert level not in states
            states[level]=args[0].detach().clone()
        return grab
    for level in LEVELS:handles.append(student.model[level].register_forward_pre_hook(listener(level)))
    _,held=checked(ds)
    fit,hold=sample_set(ds)
    assert [f[0].name for f in held]==[f[0].name for f in hold]
    records=[];readings=[];high=0.
    for part,images in enumerate([fit,hold]):
        n=0
        for x,tar,thin in read_images(ds,images,4):
            if not thin.any():n+=len(x);continue
            states.clear()
            student(x)
            assert set(states)==set(LEVELS)
            scores={}
            for k in LEVELS:
                a=states[k]
                results=[]
                for method in KINDS:
                    y=detail(a,method)
                    if n<24:
                        exact=validate(a.numpy().astype(float),method)
                        err=np.max(abs(y.numpy()-exact))
                        high=max(high,float(err))
                        np.testing.assert_allclose(y.numpy(),exact,atol=2.e-5,rtol=1.e-5)
                    r=y.double().reshape(len(a),2,a.shape[1],y.shape[-2],y.shape[-1]).square().sum(2)
                    results.append(r.numpy())
                scores[k]=np.stack(results,1)
            for b in range(len(x)):
                name=images[n+b][0].name
                gt=xywh2xyxy(tar[b,tar[b,:,3]>0,1:].double()).numpy()
                keep=thin[b,:len(gt)].numpy()
                if not keep.any():continue
                row=[]
                for k,step in zip(LEVELS,(16,32)):
                    g=area(gt,step)
                    bg=(g.sum(0)==0)
                    if ds=="gc10":
                        v=np.arange(len(bg))*step
                        bg&=((v>=163)&(v+step<=476))[:,None]
                    y=scores[k][b]
                    obj=np.einsum("ahw,mlhw->aml",g[keep],y)
                    raw=(y*bg).sum((-2,-1))
                    row.append(np.stack((obj,np.broadcast_to(raw,obj.shape)),axis=-2))
                for j in np.flatnonzero(keep):
                    direction=int((gt[j,2:]-gt[j,:2]).argmin())
                    records.append([str(part),name,str(j+1),student.names[int(tar[b,j,0])],str(direction)])
                readings.append(np.stack(row,1))
            n+=len(x)
        assert n==len(images)
    for h in handles:h.remove()
    info=np.asarray(records)
    assert int((info[:,0]=="1").sum())==dict(neu=46,gc10=34)[ds]
    energies=np.concatenate(readings)
    assert energies.shape==(len(info),2,3,2,2)
    f=route(ds,s)
    with f.open("xb")as stream:np.savez_compressed(stream,info=info,energy=energies,error=high,lock=digest(LOCK),initial=meta['initial_state_sha256'])
    put(f.with_suffix(".json"),serial(dict(created=now(),file=digest(f),error=high,objects=len(info))))
    print(now(),ds,s,len(info),high,flush=True)

def table(rows):
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()

def report(limit,action):
    assert inputs()==read(LOCK)["files"]
    seeds=SEEDS if limit=="all"else SEEDS[:1]
    short=[];objects=[];decisions={};files={}
    doc=["# 两次降采样前的真实特征方向","",
         "[预设](训练图预设.md) · [方法](共同差分推导.md) · [计算](../../scripts/cosection/observe.py)","",
         "用与细长标注相垂直方向的能量占两轴之和的百分比。原始输入来自压缩后的起始权重，标注内的粗格按相交面积加权。两个层级等权，保留来源的每个标注等权，方向互换会使占比变为 100 减原读数。背景按同图同方向另算。","",
         "|库|种子|标注|共同差|算术平均|同号较大|共同差背景|背景缺失|有效覆盖|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATA:
        scores=[]
        for s in seeds:
            f=route(ds,s)
            files[f.name]=digest(f)
            assert files[f.name]==read(f.with_suffix(".json"))["file"]
            with np.load(f,allow_pickle=False)as z:
                assert str(z["lock"])==digest(LOCK)
                e=z["energy"];info=z["info"]
                assert str(z["initial"])==read(RUNS/"transverse"/"initial"/f"tv_{ds}_ordinary_s{s}"/"summary.json")["initial_state_sha256"]
            a=e.sum(-1)
            b=e[...,0]
            den=np.divide(b,a,where=a>0,out=np.full_like(b,.5))
            norm=np.where((info[:,4]=="0")[:,None,None,None],den,1-den)
            own=norm[:,:,:,0].mean(1)
            mask=(a[:,:,:,1]>0)
            n=mask.sum(1)
            bg=np.divide((norm[:,:,:,1]*mask).sum(1),n,out=np.zeros_like(own),where=n>0)
            live=(a[:,:,0,0]>0).any(1)
            for i,(p,name,index,cls,v) in enumerate(info):
                for k,m in enumerate(KINDS):
                    objects.append(dict(dataset=ds,seed=s,split=int(p),name=name,ordinal=index,cls=cls,short_axis=int(v),kind=m,
                            object=own[i,k],background=bg[i,k]if n[i,k]>0 else None,levels=n[i,k],positive=(a[i,:,k,0]>0).any()))
            keep=info[:,0]=="1"
            both=keep&(n[:,0]>0)
            row=np.r_[own[keep].mean(0),own[both,0].mean()-bg[both,0].mean(),live[keep].mean()]
            scores.append(row)
            short.append(dict(dataset=ds,seed=s,n=int(keep.sum()),shared=row[0],mean=row[1],larger=row[2],contrast=row[3],
                              coverage=row[4],bg=bg[both,0].mean(),missing=(keep&~both).sum()))
            doc.append(f"|{ds.upper()}|{s}|{keep.sum()}|{100*row[0]:.3f}|{100*row[1]:.3f}|{100*row[2]:.3f}|{100*bg[both,0].mean():.3f}|{(keep&~both).sum()}|{row[4]:.2%}|")
        h,m,b,c,q=np.mean(scores,0)
        decisions[ds]=dict(normal=bool(h>.5),against_mean=bool(h>m),against_larger=bool(h>b),above_background=bool(c>0),coverage=bool(q>=.9))
        print(ds,np.mean(scores,0),decisions[ds])
    go=all(all(x.values())for x in decisions.values())
    doc+=["","满足预设方向选择性条件。" if go else "未通过全部条件，停止该项实训。",
          "幅值小于其他方法可能来自收缩本身。测量反映初始特征图的方向选择性，不推算为检测 AP 或加速。"]
    receipt=dict(lock=digest(LOCK),files=files,decision=decisions,proceed=go)
    for k,value in [(f"orientation_{limit}.json",serial(receipt)),(f"方向选择性{limit}.md",("\n".join(doc)+"\n").encode()),
                    (f"summary{limit}.csv",table(short)),(f"objects{limit}.csv",table(objects))]:
        if action=='write':put(REPORT/k,value)
        assert (REPORT/k).read_bytes()==value
    print("proceed",go)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("lock","neu","gc10","write","verify"))
    ap.add_argument("limit",nargs="?",choices=("42","43","44","all"))
    a=ap.parse_args()
    environment()
    if a.mode=="lock":
        assert not LOCK.exists()
        WORK.mkdir(exist_ok=True)
        put(LOCK,serial(dict(time=now(),files=inputs(),numeric=verify())))
        print(now(),digest(LOCK))
    elif a.mode in DATA:capture(a.mode,int(a.limit))
    else:report(a.limit,a.mode)
