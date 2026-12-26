"""Fixed detector head evidence for the spatial teacher projection."""
import argparse,json
from statistics import mean
import numpy as np
from scripts.transverse.observe import (REPORT,WORK,LOCK,PRE,read_json,digest,now,save,table,DATA,
                                         overlap,support,valid)
from scripts.visibility.statistics import DOMINANT

TAGS=("teacher","student","fixed","short","along")


def detail(ds):
    valid(ds)
    with np.load(PRE/f"{ds}.npz",allow_pickle=False) as z:
        names,gt,ptr,pos=[z[k] for k in ("names","truths","index","cells")]
    with np.load(WORK/ds/"head.npz",allow_pickle=False) as z:
        assert str(z["lock"])==digest(LOCK)
        pred,norm=z["pred"].astype(float),z["squares"].astype(float)
    rows=[]
    for k,r in enumerate(names):
        a=gt[k]
        wh=a[2:]-a[:2]
        short=wh.argmin()
        span=[short,short+2]
        where=slice(*ptr[k:k+2])
        y=pred[[0,1,2,3+short,4-short],where]
        z=norm[where][:,[0,1+short,2-short]]
        iou=overlap(a,y[0,:,:4])
        inside=np.flatnonzero(iou>=.5)
        primary=inside[np.argmax(y[0,inside,4])] if len(inside) else None
        x=dict(dataset=ds,image=r[1],number=int(r[2]),source=r[3],name=r[4],thin=int(r[5]),
               short="xy"[short],width=float(wh.min()),eligible=len(inside),
               grid=None if primary is None else int(pos[where][primary]))
        for idx,tag in enumerate(TAGS):
            boxes=y[idx]
            candidate=boxes[:,span]
            s,i=support(a,boxes[:,:4],boxes[:,4])
            x[tag+"_support"]=float(s.mean())
            values=dict(iou=i,prob=boxes[:,4],truth=abs(candidate-a[span]).mean(1)/wh.min(),
                        error=abs(candidate-y[0][:,span]).mean(1)/wh.min(),
                        center=abs(candidate.mean(1)-y[0][:,span].mean(1))/wh.min(),
                        size=abs(np.diff(candidate,axis=1)[:,0]-np.diff(y[0][:,span],axis=1)[:,0])/wh.min())
            if tag in ("along","short"):
                values["fraction"]=z[:,idx-2]/np.maximum(z[:,0],1e-15)
            for f,v in values.items():
                x[tag+"_"+f]=None if primary is None else float(v[primary])
                x[tag+"_"+f+"_all"]=None if primary is None else float(v[inside].mean())
        rows.append(x)
    return rows


def main(verify):
    summary=[]
    full=[]
    for ds in DATA:
        rows=detail(ds)
        full+=rows
        dom=DOMINANT[ds]
        for group in ("all","other","slender",dom,"outside_dominant",*(["inclusion"] if ds=="neu" else [])):
            v=[x for x in rows if group=="all" or (x["thin"] and (group=="slender" or group==x["name"] or
                                      (group=="outside_dominant" and x["name"]!=dom))) or (not x["thin"] and group=="other")]
            approved=[x for x in v if x["eligible"]]
            assert len(approved)
            rec=dict(dataset=ds,group=group,n=len(v),used=len(approved),sources=len({x["source"] for x in approved}),
                     positions=sum(x["eligible"] for x in approved))
            for key in list(rows[0])[10:]:
                rec[key]=mean(t[key] for t in (v if key.endswith("support") else approved))
            rec["wins"]=sum(x["short_error"]<x["along_error"] for x in approved)
            rec["recovery"]=1-rec["short_error"]/rec["fixed_error"]
            rec["long_recovery"]=1-rec["along_error"]/rec["fixed_error"]
            summary.append(rec)
    table("feature_targets.csv",full,verify,folder=REPORT)
    table("feature_summary.csv",summary,verify,folder=REPORT)
    save(REPORT/"observations.json",(json.dumps(dict(signature=digest(LOCK),raw={k:valid(k) for k in DATA},
                groups=summary),indent=2,allow_nan=False,ensure_ascii=False)+"\n").encode(),verify)
    lines=["# 只恢复相邻位置可以表示的特征变化","",
      "固定同一个全宽预测头，使用每库种子 42 和 64 张保留训练图。对每框取中心在其内部、教师 IoU 至少 0.50 且教师同类分数最高的格点。其余合格格点先按框平均，另见下表。根据原标注判定长、短方向。差值及能量分别以真值短边和该位置压缩残差的平方范数为分母。","",
      "[方法与取数顺序](特征干预记录.md) · [原始明细](feature_targets.csv) · [全部分组](feature_summary.csv) · [计算脚本](../../scripts/transverse/readout.py)","",
      "## 短轴两端相对教师的平均绝对差","",
      "|库与分组|合格框|恢复前|恢复短向|恢复长向|短向更接近的框|短向能量占比|长向能量占比|",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in summary:
        g=lambda k:f"{x[k]:.3%}"
        lines.append(f"|{x['dataset']} · {x['group']}|{x['used']}/{x['n']}|"+'|'.join(g(k+"_error") for k in TAGS[2:])+
             f"|{x['wins']}|{g('short_fraction')}|{g('along_fraction')}|")
    lines+=["","## 细长框上相对真值的变化","",
       "|库与干预|相对教师，全部格点|相对真值，首选格点|IoU|同类概率|候选支持度|",
       "|---|---:|---:|---:|---:|---:|"]
    for x in summary:
        if x["group"]!="slender": continue
        print(x["dataset"],"used",x["used"],"short and long reduction",x["recovery"],x["long_recovery"],"wins",x["wins"])
        for tag,label in zip(TAGS,("全宽","压缩头和压缩特征","只换成全宽头","恢复短向","恢复长向")):
            lines.append(f"|{x['dataset']} · {label}|"+'|'.join(f"{x[tag+'_'+f]:.4%}" for f in ("error_all","truth","iou","prob","support"))+"|")
    lines+=["","候选支持度在十档 IoU 下分别取框内最高同类概率，再平均，保留未达条件的真值。固定头下的响应读数与 NMS 后的精度不同。能量占比只看所选格点，干预发生在所有特征格点，不能将整次输出变化归于一个格点。两个投影的子空间可以重叠。最佳权重已有验证集选择，不能将机制检查当作独立泛化试验。",""]
    save(REPORT/"特征干预结果.md","\n".join(lines).encode(),verify)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("write","verify"))
    main(p.parse_args().action=="verify")
