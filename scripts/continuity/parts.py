"""Paired support under all eight unfused backbone / fusion / box-tower interventions. Train only."""
import argparse,copy,csv,io,itertools,json,math,os
from pathlib import Path
from statistics import mean
import numpy as np
from scripts.edge_init import torch,pretrained,state_hash
from scripts.section.sampling import setup,sample_set,read_images
from scripts.peer.prepare import generic
from models.peer.network import convert
from models.section.filters import eligible
from scripts.subspace.sample import xywh2xyxy
from scripts.visibility.statistics import save,table
from scripts.order.gate import RUNS,ROOT,DATA,read_json,digest,now

REPORT=ROOT/"reports/continuity"
WORK=RUNS/"continuity"
LOCK=REPORT/"parts_lock.json"
SEG=("backbone","neck","regression")
LEVEL=np.arange(50,100,5)/100


def low_cpu():
    setup()
    torch.set_num_threads(1)
    if os.name=="nt":
        import ctypes
        k=ctypes.windll.kernel32
        k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetPriorityClass.argtypes=(ctypes.c_void_p,ctypes.c_uint32)
        k.SetPriorityClass(k.GetCurrentProcess(),0x4000)


def checked(ds):
    path=RUNS/f"section/pilot/{ds}"
    a=read_json(path/"record.json")
    fit,hold=sample_set(ds)
    assert [p.name for p,_,_ in fit]==a["fit"] and [p.name for p,_,_ in hold]==a["hold"]
    assert len(hold)==64 and len(fit)==192
    assert digest(path/"fit.npz")==a["arrays"]["fit.npz"]
    return a,hold


def signature():
    paths=[Path(__file__),REPORT/"分段复原预设.md"]+[ROOT/f for f in (
          "scripts/section/sampling.py","scripts/subspace/sample.py","scripts/peer/prepare.py","scripts/edge_init.py",
          "models/section/filters.py","models/peer/network.py","models/regression.py","scripts/visibility/statistics.py")]
    sample={}
    for ds in DATA:
        record,hold=checked(ds)
        parent=RUNS/f"{ds}_fullspan_s42/weights/last.pt"
        assert digest(parent)==record["source_hash"]
        paths.extend((parent,RUNS/f"section/pilot/{ds}/fit.npz",RUNS/f"section/pilot/{ds}/record.json"))
        sample[ds]=[]
        for path,_,src in hold:
            assert path.parent.resolve()==ROOT/f"data/{ds}/images/train"
            label=ROOT/f"data/{ds}/labels/train/{path.stem}.txt"
            sample[ds].append((path.name,str(src),digest(path),digest(label) if label.exists() else None))
    return dict(files={p.relative_to(ROOT).as_posix():digest(p) for p in paths},sample=sample)


def freeze():
    assert not LOCK.exists() and not WORK.exists()
    proof=signature()
    with LOCK.open("x",encoding="utf-8") as out:
        json.dump(dict(time=now(),**proof),out,allow_nan=False,ensure_ascii=False,indent=2)
    print("Frozen",digest(LOCK),flush=True)


def mask_names(net):
    parts=[[] for _ in range(3)]
    for k in eligible(net):
        index=int(k.split(".")[1])
        parts[0 if index<11 else 1 if index<23 else 2].append(k)
    assert list(map(len,parts))==[11,10,6]
    return parts


def variant(dense,compact,parts,mask):
    net=copy.deepcopy(dense)
    for group,names in enumerate(parts):
        if mask&(1<<group):
            for name in names:
                prefix,key=name.rsplit(".",1)
                setattr(net.get_submodule(prefix),key,compact.get_submodule(name))
    net.eval().requires_grad_(False)
    if mask in (0,7):
        assert state_hash(net)==state_hash(compact if mask==7 else dense)
    return net


def cells():
    g=[]
    for stride in (8,16,32):
        x=(np.arange(640//stride)+.5)*stride
        g.append(np.stack(np.meshgrid(x,x),axis=-1).reshape(-1,2))
    return np.concatenate(g,0)


def overlap(a,b):
    q=(np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).clip(0).prod(1)
    return q/((a[2:]-a[:2]).prod()+(b[:,2:]-b[:,:2]).prod(1)-q).clip(1.e-20)


def support(truth,boxes,prob):
    ov=overlap(truth,boxes)
    weighted=(ov[:,None]>=LEVEL)*prob[:,None]
    return weighted.max(0,initial=0.),ov


@torch.inference_mode()
def measure(ds):
    record,hold=checked(ds)
    out=WORK/f"{ds}.npz"
    assert not out.exists()
    parent,_=pretrained(ds,42,"fullspan",torch.device("cpu"))
    parts=mask_names(parent)
    comp,approx=convert(parent,generic(RUNS/f"section/pilot/{ds}/fit.npz"))
    assert state_hash(comp)==record["state"]["standard"]
    comp.eval()
    del approx
    names=[]
    truths=[]
    which=[]
    sample=[]
    cells_xy=cells()
    for j,(x,t,thin) in enumerate(read_images(ds,hold,1)):
        path,_,src=hold[j]
        sample.append(x)
        for i,box in enumerate(t[0]):
            if box[3]<=0 or box[4]<=0:
                continue
            bounds=xywh2xyxy(box[None,1:])[0].numpy().astype(float)
            ix=np.where(((cells_xy>bounds[:2])&(cells_xy<bounds[2:])).all(1))[0]
            names.append([str(j),path.name,str(i+1),str(src),str(parent.names[int(box[0])]),str(int(thin[0,i]))])
            truths.append(bounds)
            which.append((j,int(box[0]),ix))
    assert len(sample)==64 and sum(int(x[5]) for x in names)==dict(neu=46,gc10=34)[ds]
    low=np.cumsum([0]+[len(ix) for j,c,ix in which])
    poses=np.concatenate([ix for j,c,ix in which])
    values=np.full((8,len(poses),5),np.nan,dtype=np.float32)
    for m in range(8):
        model=variant(parent,comp,parts,m)
        for j in range(0,len(sample),2):
            batch=torch.cat(sample[j:j+2],0)
            predictions=model(batch)[0]
            assert predictions.shape==(2,4+len(parent.names),8400)
            for k,(ind,cat,ix) in enumerate(which):
                if not j<=ind<j+len(batch):
                    continue
                y=predictions[ind-j]
                coords=xywh2xyxy(y[:4,ix].T)
                values[m,low[k]:low[k+1],:4]=coords.numpy()
                values[m,low[k]:low[k+1],4]=y[4+cat,ix].numpy()
        del model
        assert np.isfinite(values[m]).all() and np.all((0<=values[m,:,4])&(values[m,:,4]<=1))
        print(now(),ds,"mask",m,"completed, raw",len(poses),flush=True)
    WORK.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out,lock=digest(LOCK),names=np.array(names),truths=truths,index=low,cells=poses,raw=values)


def expand(ds):
    out=WORK/f"{ds}.npz"
    rows=[]
    with np.load(out,allow_pickle=False) as f:
        assert str(f["lock"])==digest(LOCK)
        names,truth,low,poses,values=[f[k] for k in ("names","truths","index","cells","raw")]
    grid=cells()
    assert len(low)==len(names)+1 and values.shape==(8,len(poses),5)
    for i,(idx,image,number,src,cls,thin) in enumerate(names):
        indices=poses[low[i]:low[i+1]]
        t=truth[i]
        assert np.array_equal(indices,np.where(((grid>t[:2])&(grid<t[2:])).all(1))[0])
        a=values[:,low[i]:low[i+1]].astype(float)
        quality,overlaps=zip(*(support(t,z[:,:4],z[:,4]) for z in a))
        quality=np.array(quality)
        v=quality.mean(1)
        attribution=[[] for _ in SEG]
        for perm in itertools.permutations(range(3)):
            m=0
            for k in perm:
                u=m|(1<<k)
                attribution[k].append(v[m]-v[u])
                m=u
        change=[mean(w) for w in attribution]
        assert abs(sum(change)-v[0]+v[-1])<1.e-12
        axis=int((t[2:]-t[:2]).argmin())
        fixed={k:"" for k in ("cell","p0","p7","iou0","iou7","short0","short7")}
        if quality[0,0]>0:
            j=int(np.argmax(a[0,:,4]*(overlaps[0]>=.5)))
            fixed["cell"]=int(indices[j])
            for m in (0,7):
                e=abs(a[m,j,:4]-t)
                fixed.update({f"p{m}":a[m,j,4],f"iou{m}":overlaps[m][j],
                              f"short{m}":(e[axis]+e[axis+2])/(2*(t[axis+2]-t[axis]))})
        rows.append(dict(dataset=ds,image=image,number=int(number),source=src,cls=cls,thin=int(thin),
                         **{f"m{j}":v[j] for j in range(8)},gap=v[0]-v[-1],**dict(zip(SEG,change)),**fixed))
    return rows



def groups(ds,rows):
    for cohort in ("slender","other","all",*(("inclusion","scratches") if ds=="neu" else ("welding_line","outside_weld"))):
        def choose(x):
            if cohort=="all": return True
            if cohort=="other": return not x["thin"]
            return x["thin"] and (cohort=="slender" or (x["cls"]!="welding_line" if cohort=="outside_weld" else cohort==x["cls"]))
        r=[x for x in rows if choose(x)]
        f=[x for x in r if x["cell"]!=""]
        assert len(r)
        result=dict(dataset=ds,group=cohort,n=len(r),fixed=len(f))
        for key in ("m0","m7","gap",*SEG):
            result[key]=float(mean(x[key] for x in r))
        for key in ("p0","p7","iou0","iou7","short0","short7"):
            result[key]=float(mean(x[key] for x in f)) if f else None
        yield result


def summarize(verify):
    rows=[]
    groups_all=[]
    top=[]
    for ds in DATA:
        r=expand(ds)
        rows+=r
        g=list(groups(ds,r))
        groups_all+=g
        key=max(SEG,key=lambda k:g[0][k])
        top.append(key if g[0][key]>0 else None)
    table("part_targets.csv",rows,verify,folder=REPORT)
    table("segments.csv",groups_all,verify,folder=REPORT)
    cn={"backbone":"主干","neck":"融合","regression":"回归","all":"全部","slender":"细长","other":"其余",
        "inclusion":"细长夹杂","scratches":"细长划痕","welding_line":"焊缝线","outside_weld":"去焊缝线"}
    common=top[0] if top[0] and top[0]==top[1] else ""
    title=("两库细长框初始候选的最大净损失都来自"+cn[common]+"段。") if common else "两库没有符合同一段损失最大且为正的条件。"
    lines=["# 四核分解在哪一段改变了候选框","",title+"仅代表种子 42 的指定训练图和初始化时点。","",
       "[事前规定](分段复原预设.md) · [逐真值复算](part_targets.csv) · [分组](segments.csv) · [脚本](../../scripts/continuity/parts.py)","",
       "原始候选支持度为各重叠要求下合格格点的最大同类概率，再对十档要求求平均。百分制，损失及分段均以百分点表示。损失为全宽减压缩，正数表示下降，负值保留。","",
       "|训练图|范围|真值|全宽|分解|损失|主干|融合|回归|","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in groups_all:
        lines.append(f"|{x['dataset']}|{cn[x['group']]}|{x['n']}|"+"|".join(f"{100*x[k]:.3f}" for k in ("m0","m7","gap",*SEG))+"|")
    lines+=["","每一段的贡献对三段的六种使用顺序求平均。每个框的三项贡献之和与全模型差异相等，误差小于 10⁻¹²。","",
       "## 固定全宽格点","",
       "|训练图|范围|能定位|同类概率|IoU|短轴平均边误差|","|---|---|---:|---:|---:|---:|"]
    for x in groups_all:
        def pair(a):
            return f"{100*x[a+'0']:.2f} → {100*x[a+'7']:.2f}" if x["fixed"] else "—"
        lines.append(f"|{x['dataset']}|{cn[x['group']]}|{x['fixed']} / {x['n']}|{pair('p')}|{pair('iou')}|{pair('short')}|")
    lines+=["","按全宽 IoU≥0.50 的最高同类概率位置固定索引，列出全宽到初值的变化。短轴两端绝对偏差取平均再除以真值短边，三列均为百分数。位置可以被其他预测接替。这些真值上允许重用格点，没有扣除误报，不能解读为 AP。","",
       "两库各使用预先保留的 64 张训练图，原始模型训练已看过。未调整权重、训练计划、选权或任何部署逻辑。这个读数不能证明同一段决定了训练结束后的性能。",""]
    save(REPORT/"分段复原结果.md","\n".join(lines).encode(),verify)
    report=dict(lock=digest(LOCK),observations={d:digest(WORK/f"{d}.npz") for d in DATA},
             common=common,rows=len(rows),groups=groups_all)
    save(REPORT/"parts.json",(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode(),verify)
    print(title,len(rows),"training targets",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("check","lock","measure","write","verify"))
    a=p.parse_args().mode
    low_cpu()
    if a=="check":
        for ds in DATA:
            record,_=checked(ds)
            parent,_=pretrained(ds,42,"fullspan",torch.device("cpu"))
            parts=mask_names(parent)
            comp,_=convert(parent,generic(RUNS/f"section/pilot/{ds}/fit.npz"))
            assert state_hash(comp)==record["state"]["standard"]
            for m in (0,7):
                variant(parent,comp,parts,m)
            print(ds,list(map(len,parts)),"alignment verified",flush=True)
    elif a=="lock": freeze()
    elif a=="measure":
        signed=read_json(LOCK)
        signed.pop("time")
        assert signed==json.loads(json.dumps(signature()))
        for ds in DATA:
            measure(ds)
    else:
        for f,h in read_json(LOCK)["files"].items():
            assert digest(ROOT/f)==h
        summarize(a=="verify")
