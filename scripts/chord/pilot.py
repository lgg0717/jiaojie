"""Prespecified training-image feasibility of joint interpolation and a protected fusion trunk."""
import argparse,json,copy
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from scripts.continuity.parts import (WORK as PRE,LOCK as PRIOR,checked,pretrained,read_images,xywh2xyxy,
     cells,overlap,support,ROOT,RUNS,DATA,read_json,digest,now,save,table,LEVEL,setup,state_hash,generic)
from scripts.subspace.diagnose import BASE,profile_model
from scripts.edge_init import load_checkpoint
from models.chord.geometry import projection,iou
from models.chord.fusion import verify_model,layout,convert
from models.peer.network import convert as baseline

REPORT=ROOT/"reports/chord"
LOCK=REPORT/"pilot_lock.json"
WORK=RUNS/"chord/pilot"


def source(ds,kind):
    assert kind in ("fullspan","r0")
    return RUNS/f"{ds}_{kind}_s42/weights/best.pt"


def assets():
    files=[Path(__file__),REPORT/"训练图预设.md",PRIOR,
           ROOT/"reports/continuity/parts.json",ROOT/"reports/continuity/共同起点.md",
           ROOT/"reports/continuity/lineage.csv",ROOT/"scripts/continuity/lineage.py",
           ROOT/"models/chord/fusion.py",ROOT/"models/chord/geometry.py"]
    for f,h in read_json(PRIOR)["files"].items():
        assert digest(ROOT/f)==h
        files.append(ROOT/f)
    for ds in DATA:
        name=PRE/f"{ds}.npz"
        assert digest(name)==read_json(ROOT/"reports/continuity/parts.json")["observations"][ds]
        files.append(name)
        for v in ("r0","fullspan"):
            p=source(ds,v)
            record=p.parent.parent/"record.json"
            r=read_json(record)
            assert r["best_sha256"]==digest(p) and r["status"]=="completed" and r["epochs"]==100
            files.extend((p,record))
    return {f.relative_to(ROOT).as_posix():digest(f) for f in files}


def test():
    rng=np.random.default_rng(20261218)
    def box():
        lo=rng.uniform(-2.,0.,(2048,2))
        size=rng.uniform(.2,3.,(2048,2))
        return torch.tensor(np.column_stack([lo,lo+size]))
    a,b,t=box(),box(),box()
    grid=torch.linspace(0,1,201,dtype=a.dtype)[None,:,None]
    for along in (False,True):
        q=projection(a,b,t,along)
        assert (q["whole_iou"]<=q["switched_iou"]).all() and (q["switched_iou"]<=q["overlap"]).all()
        j=(t[:,2:]-t[:,:2]).argmax(1) if along else (t[:,2:]-t[:,:2]).argmin(1)
        index=torch.arange(4)[None,:]%2==j[:,None]
        linear=(1-grid)*a[:,None]+grid*b[:,None]
        dense=torch.stack([iou(torch.where(index[:,None],linear,v[:,None]),t[:,None]).amax(1) for v in (a,b)]).amax(0)
        assert (q["overlap"]+1.e-10>=dense).all()
        torch.testing.assert_close(q["overlap"],projection(b,a,t,along)["overlap"],atol=1.e-11,rtol=1.e-11)
        torch.testing.assert_close(q["overlap"],projection(a[:,[1,0,3,2]],b[:,[1,0,3,2]],t[:,[1,0,3,2]],along)["overlap"])
        torch.testing.assert_close(iou(q["box"],t),q["overlap"])
        torch.testing.assert_close(projection(a,a,t,along)["box"],a)
    fixed=torch.tensor([[0.,0.,2.,10.]])
    left,right=[fixed+torch.tensor([u,0,u,0]) for u in (-.5,.5)]
    q=projection(left,right,fixed)
    assert q["overlap"].item()==1. and q["coefficient"].item()==.5
    print("Both axes, 2048 boxes, dense grid, symmetry, ties and exact midpoint verified",flush=True)


@torch.no_grad()
def make(ds):
    original,_=pretrained(ds,42,"fullspan",torch.device("cpu"))
    stat=generic(RUNS/f"section/pilot/{ds}/fit.npz")
    full,_=baseline(original,stat)
    assert state_hash(full)==read_json(RUNS/f"section/pilot/{ds}/record.json")["state"]["standard"]
    revised,dense=convert(original,stat)
    nc=original.model[-1].nc
    count=verify_model(revised,nc)
    assert all(torch.equal(a,b) for a,b in zip(original.model[11:23].state_dict().values(),
                    revised.model[11:23].state_dict().values(),strict=True))
    size,ops=profile_model(revised.eval())
    std,baseline_ops=BASE[ds]
    assert size==count==std-652416
    meta=dict(parameters=size,ops=ops+51200,parent_parameters=std,parent_ops=baseline_ops,
              ranks=layout(original),state=state_hash(revised))
    assert size<=.75*std and meta["ops"]<=.75*baseline_ops
    assert len(meta["ranks"])==17
    return meta,original,full,revised,dense


@torch.inference_mode()
def measure(ds,check=False):
    root=WORK/ds
    if root.exists() and not check:
        rec=read_json(root/"record.json")
        assert rec["lock"]==digest(LOCK) and rec["sha256"]==digest(root/"cells.npz")
        print(ds,"verified existing observation",flush=True)
        return
    assert not root.exists()
    j,paths=checked(ds)
    assert [tuple(p) for p in read_json(PRIOR)["sample"][ds]]==[
        (p.name,str(sid),digest(p),digest(p.parents[2]/"labels/train"/(p.stem+".txt")) if
        (p.parents[2]/"labels/train"/(p.stem+".txt")).exists() else None) for p,_,sid in paths]
    meta,parent,old,new,dense=make(ds)
    with np.load(PRE/f"{ds}.npz",allow_pickle=False) as z:
        descriptors,truth,ptr,positions=[z[k] for k in ("names","truths","index","cells")]
    teachers=[]
    for v in ("r0","fullspan"):
        net=load_checkpoint(source(ds,v),device=torch.device("cpu"),fuse=False)[0].eval().float().requires_grad_(False)
        assert getattr(net.model[-1].dfl,"mode","base")==("base" if v=="r0" else "span")
        teachers.append(net)
    start=now()
    print(ds,"collecting",len(paths),"training inputs",flush=True)
    raw=np.full((5,len(positions),5),np.nan,dtype=np.float32)
    stack=[parent,old,new,*teachers]
    for net in [*stack,dense]:
        net.eval().cuda()
    peak=0.
    for j,(batch,labels,flags) in enumerate(read_images(ds,paths,2)):
        if check and j>=2:
            with np.load(PRE/f"{ds}.npz",allow_pickle=False) as z:
                original=z["raw"][[0,7]]
            ix=int(ptr[(descriptors[:,0].astype(int)<4).sum()])
            gaps=abs(raw[:2,:ix]-original[:,:ix])
            print(ds,ix,"first two batches, dense conversion error",peak,"previous CPU difference",
                  gaps[:,:,:4].max(),gaps[:,:,4].max(),flush=True)
            assert gaps[:,:,:4].max()<.3 and gaps[:,:,4].max()<.005
            return
        x=batch.cuda()
        outputs=[net(x)[0] for net in stack]
        if not j:
            peak=float((outputs[2]-dense(x)[0]).abs().max())
            assert peak<.1,peak
        for k,row in enumerate(descriptors):
            m=int(row[0])-j*2
            if not 0<=m<len(batch): continue
            idx=int(row[2])-1
            assert paths[m+j*2][0].name==row[1] and int(flags[m,idx])==int(row[5])
            np.testing.assert_allclose(truth[k],xywh2xyxy(labels[m,idx:idx+1,1:])[0].numpy(),atol=1e-5)
            start0,stop=ptr[k:k+2]
            at=torch.as_tensor(positions[start0:stop],device="cuda")
            cls=int(labels[m,idx,0])
            assert str(parent.names[cls])==row[4]
            part=torch.stack([output[m].index_select(1,at).T for output in outputs])
            vals=torch.cat([xywh2xyxy(part[:,:,:4]),part[:,:,[4+cls]]],2)
            raw[:,start0:stop]=vals.cpu().numpy()
    assert np.isfinite(raw).all() and np.all((raw[:,:,4]>=0)&(raw[:,:,4]<=1))
    root.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(root/"cells.npz",lock=digest(LOCK),raw=raw)
    meta.update(sha256=digest(root/"cells.npz"),lock=digest(LOCK),created=start,finished=now(),first_dense_error=peak)
    (root/"record.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(ds,"training cells",len(positions),"max dense discrepancy",peak,flush=True)


def reduce(ds):
    root=WORK/ds
    info=read_json(root/"record.json")
    assert digest(LOCK)==info["lock"] and info["sha256"]==digest(root/"cells.npz")
    with np.load(PRE/f"{ds}.npz",allow_pickle=False) as z:
        names,gt,ptr,pos=[z[k] for k in ("names","truths","index","cells")]
        original=z["raw"][[0,7]]
    with np.load(root/"cells.npz",allow_pickle=False) as z:
        assert str(z["lock"])==digest(LOCK)
        raw=z["raw"].astype(float)
    gaps=abs(raw[:2]-original)
    assert gaps[:,:,:4].max()<.3 and gaps[:,:,4].max()<.005
    rows=[]
    for n,r in enumerate(names):
        s=slice(*ptr[n:n+2])
        st=raw[:,s]
        gt0=gt[n]
        ss=[float(support(gt0,x[:,:4],x[:,4])[0].mean()) for x in st]
        item=dict(dataset=ds,image=r[1],number=int(r[2]),source=r[3],cls=r[4],thin=int(r[5]),
                  parent=ss[0],all_layers=ss[1],intact=ss[2],teacher0=ss[3],teacher1=ss[4],
                  gain=ss[2]-ss[1])
        xx,yy=st[-2:]
        ia=overlap(gt0,xx[:,:4])
        ib=overlap(gt0,yy[:,:4])
        use=np.flatnonzero((ia>=.50)&(ib>=.50))
        item.update(valid=len(use),cell=None,prob=None,which=None,fraction=None)
        fields=["r0","span","whole","swap","chord","along"]
        for key in fields:
            item[key]=item[key+"_bins"]=item[key+"_avg"]=None
        if len(use):
            a,b=[torch.tensor(x[use,:4]) for x in (xx,yy)]
            truth=torch.tensor(gt0[None]).expand_as(a)
            v=projection(a,b,truth)
            cross=projection(a,b,truth,True)
            prob=np.minimum(xx[use,4],yy[use,4])
            i=prob.argmax()
            item.update(cell=int(pos[s][use[i]]),prob=float(prob[i]),which=int(v["index"][i]),
                        fraction=float(v["coefficient"][i]))
            for key,values in zip(fields,[v["a_iou"],v["b_iou"],v["whole_iou"],v["switched_iou"],v["overlap"],cross["overlap"]]):
                item[key]=float(values[i])
                item[key+"_bins"]=int((values[i].item()>=LEVEL).sum())
                item[key+"_avg"]=float(values.mean())
            assert item["chord"]>=item["swap"]>=item["whole"]
        rows.append(item)
    panels=[]
    for group in ["all","slender","other"]+(["inclusion","scratches"] if ds=="neu" else ["welding_line","outside_weld"]):
        if group=="all":
            g=rows
        elif group=="other":
            g=[x for x in rows if not x["thin"]]
        else:
            g=[x for x in rows if x["thin"] and (group=="slender" or (x["cls"]!="welding_line" if group=="outside_weld" else x["cls"]==group))]
        if not g: continue
        sub=[r for r in g if r["valid"]]
        d=dict(dataset=ds,group=group,targets=len(g),used=len(sub),positions=sum(i["valid"] for i in g),
               inside=sum(y["which"]>=4 for y in sub),improved=sum(y["chord_bins"]>y["swap_bins"] for y in sub))
        for key in ("parent","all_layers","intact","gain"):
            d[key]=mean(z[key] for z in g)
        for key in fields:
            for suffix in ("","_bins","_avg"):
                d[key+suffix]=mean(z[key+suffix] for z in sub) if sub else None
        panels.append(d)
    p,=[g for g in panels if g["group"]=="slender"]
    allgt=panels[0]
    approved=p["used"]*2>=p["targets"] and p["improved"]*10>=p["used"] and p["chord"]>p["swap"]
    preserve=p["gain"]>0 and allgt["gain"]>0
    budget=info["parameters"]<=.75*info["parent_parameters"] and info["ops"]<=.75*info["parent_ops"]
    checks=dict(geometry=approved,fusion=preserve,budget=budget,max_coord=float(gaps[:,:,:4].max()),
                max_score=float(gaps[:,:,4].max()),digest=digest(root/"record.json"),raw=info["sha256"])
    return rows,panels,checks


def report(verify):
    records=[]
    items=[]
    tests={}
    for ds in DATA:
        a,b,q=reduce(ds)
        records+=a
        items+=b
        tests[ds]=q
    table("pilot_targets.csv",records,verify,folder=REPORT)
    table("pilot_summary.csv",items,verify,folder=REPORT)
    go=all(q[k] for q in tests.values() for k in ("fusion","geometry","budget"))
    s=dict(lock=digest(LOCK),eligible=go,checks=tests)
    save(REPORT/"pilot.json",(json.dumps(s,indent=2,allow_nan=False)+"\n").encode(),verify)
    msg="满足两库训练图条件。仍须按上一研究停止条件和本项独立实训结果判断。" if go else "未通过训练图预设，不开展这项组合实训。"
    lines=["# 同位置两种预测能否提供更准确的边界","",msg,"",
        "[预设](训练图预设.md) · [原始表](pilot_targets.csv) · [分组](pilot_summary.csv) · [代码](../../scripts/chord/pilot.py)","",
        "先看保留特征融合前后的初始支持度。输入为每库各 64 张训练图，种子 42 的全宽跨度模型第 100 轮为同一母模型。按真值内部格点，对十个 IoU 要求分别找最高同类概率，取十档平均。无误报惩罚，不是 AP。单位为百分数，差值为百分点。","",
        "|库|分组|真值|全宽|27 层分解|保留融合|变化|","|---|---|---:|---:|---:|---:|---:|"]
    for x in items:
        lines.append(f"|{x['dataset']}|{x['group']}|{x['targets']}|"+"|".join(f"{100*x[k]:.3f}" for k in ("parent","all_layers","intact","gain"))+"|")
    lines+=["","## 从两位老师构造训练框","",
        "改用同种子两份按全类选出的最佳权重。格点中心在真值内，两个老师各自的 IoU 都至少 0.50。取同类概率较小值最大的一个位置，各真值等权。括号内是当作监督时通过 0.50 到 0.95 的平均门槛数。提升数为相对四种整段交换至少多通过一档。长轴插值只作几何参照。","",
        "|库|分组|合格框|选整框|可换整轴|短轴插值|长轴插值|提升数|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in items:
        if x["group"] in ("all","other"): continue
        fmt=lambda k:f"{x[k]:.4f} ({x[k+'_bins']:.2f})" if x["used"] else "—"
        lines.append(f"|{x['dataset']}|{x['group']}|{x['used']}/{x['targets']}|"+"|".join(fmt(k) for k in ("whole","swap","chord","along"))+f"|{x['improved']}|")
    lines+=["","## 结构实测",""]
    for ds in DATA:
        info=read_json(WORK/ds/"record.json")
        lines.append(f"- {ds} 使用 {info['parameters']:,} 个参数，未融合 640 输入 {info['ops']/1e9:.7f} GFLOPs，分别减少 {1-info['parameters']/info['parent_parameters']:.3%}、{1-info['ops']/info['parent_ops']:.3%}。")
    lines+=["","检查使用训练标签求几何上界，没有把这些辅助框用于推理。先用真实末轮比较辅助结构，主项检查另取两份最佳权重。各表不能拼接成预测结果。",""]
    save(REPORT/"训练图结果.md","\n".join(lines).encode(),verify)
    print(msg,tests,flush=True)


def main(action):
    torch.set_num_threads(1)
    test()
    if action=="unit":
        for ds in DATA:
            meta,*_=make(ds)
            print(ds,meta["parameters"],meta["ops"],flush=True)
    elif action=="check":
        setup()
        for ds in DATA:
            measure(ds,check=True)
    elif action=="lock":
        assert not LOCK.exists() and not WORK.exists()
        with LOCK.open("x",encoding="utf8") as f:
            json.dump(dict(time=now(),files=assets()),f,allow_nan=False,ensure_ascii=False,indent=2)
        print(now(),digest(LOCK),"registered",flush=True)
    else:
        assert assets()==read_json(LOCK)["files"]
        if action=="measure":
            setup()
            for ds in DATA:
                measure(ds)
        else:
            report(action=="verify")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("unit","check","lock","measure","write","verify"))
    main(p.parse_args().action)
