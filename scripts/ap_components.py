"""Decompose changes in validation AP at the ten original thresholds, with fixed post-NMS matches."""
import argparse
import csv
import io
import itertools
from collections import defaultdict
import numpy as np
from scripts.status import REPORT
from scripts.metrics import load_run, pool, integrate

MODELS=("r0","fpn","p3dw","direct","fullspan","fpnspan","p3dwspan","dspan")
PAIRS=(("r0","dspan","R0 → D + Span"),("r0","fpn","R0 → FPN"),("fullspan","fpnspan","R0 + Span → FPN + Span"),
       ("p3dw","direct","P3-DW → D"),("p3dwspan","dspan","P3-DW + Span → D + Span"),
       ("r0","fullspan","R0 → R0 + Span"),("fpn","fpnspan","FPN → FPN + Span"),
       ("p3dw","p3dwspan","P3-DW → P3-DW + Span"),("direct","dspan","D → D + Span"))
METRICS={"all":"全类","slender":"细长","other":"非细长"}
THRESHOLDS=list(range(50,96,5))
SEEDS=(42,43,44)


def test():
    n=0
    for count in range(1,9):
        for hits in range(count+1):
            total=hits+3
            high=integrate(np.arange(count)<hits,total)
            outcomes=[]
            for inds in itertools.combinations(range(count),hits):
                arr=np.zeros(count,bool)
                arr[list(inds)]=True
                outcomes.append(integrate(arr,total))
                n+=1
            assert max(outcomes)==high
    return n


def load(file):
    with (REPORT/(file+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def persist(file,rows,verify):
    stream=io.StringIO(newline="")
    out=csv.DictWriter(stream,fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
    b=stream.getvalue().encode("utf-8-sig")
    p=REPORT/(file+".csv")
    if verify:
        assert b==p.read_bytes(),file
    else:
        p.write_bytes(b)


def point(run,metric):
    totals,_,names,_,state=pool(run,metric)
    totals=totals.sum(0)
    weight=(totals>0).astype(float) if metric=="all" else totals.astype(float)
    weight/=weight.sum()
    np.testing.assert_allclose(100*np.array(run["iou_thresholds"]),THRESHOLDS,rtol=0,atol=.0001)
    summ=np.zeros((10,2))
    hits=np.zeros(10,dtype=int)
    for cls,w in enumerate(weight):
        if w==0:
            continue
        rows=state[names==cls].T
        for j,vec in enumerate(rows):
            valid=vec[vec!=-2]>=0
            n=int(valid.sum())
            assert n<=totals[cls]
            hits[j]+=n
            ap=integrate(valid,totals[cls])
            bound=integrate(np.arange(len(valid))<n,totals[cls])
            assert ap<=bound+1e-12
            summ[j]+=np.array((ap,bound))*(w*100)
    return summ,hits


def collect():
    reference={(r["dataset"],r["model"]):r for r in load("cell_scores")}
    observations=[]
    out=defaultdict(list)
    for d in ("neu","gc10"):
        for v in MODELS:
            for s in SEEDS:
                run=load_run(f"{d}_{v}_s{s}")
                for metric in METRICS:
                    data,hits=point(run,metric)
                    assert abs(data[:,0].mean()-float(reference[d,v][f"{metric}_s{s}"]))<1e-7
                    out[d,v,metric].append(data)
                    for k,(ap,high) in enumerate(data):
                        observations.append(dict(dataset=d,model=v,seed=s,group=metric,iou=THRESHOLDS[k],tp=int(hits[k]),
                                                 ap=ap,ceiling=high,rank_loss=high-ap))
    assert len(observations)==1440
    return out,observations


def compare(data):
    result=[]
    control={(r["dataset"],r["contrast"],r["metric"]):r for r in load("cell_effects")}
    for d in ("neu","gc10"):
        for x,y,label in PAIRS:
            for metric in METRICS:
                delta=np.array(data[d,y,metric])-np.array(data[d,x,metric])
                a=control.get((d,"change_"+x+"_"+y,metric))
                if a:
                    np.testing.assert_allclose(delta[:,:,0].mean(1),[float(a["s"+str(s)]) for s in SEEDS],rtol=0,atol=1e-7)
                for band,mask in [("all",slice(None)),("50–70",slice(5)),("75–95",slice(5,10))]:
                    values=delta[:,mask,:].mean(1)
                    ap,number=values.mean(0)
                    result.append(dict(dataset=d,baseline=x,variant=y,pair=label,group=metric,band=band,
                                       delta=ap,matched_count_part=number,rank_part=ap-number,
                                       **{f"{k}_s{s}":float(w) for s,(a0,a1) in zip(SEEDS,values,strict=True)
                                          for k,w in (("delta",a0),("count",a1),("rank",a0-a1))}))
    assert len(result)==162
    return result


def write_doc(result,n):
    out=["# 逐 IoU 核对正确匹配和排序的影响","",
         "使用三因素完整交叉消融的八个组合、两个库、三个种子。只重放复评预测。每库的每次训练分别核对全类、细长、非细长，144 个 AP 均值与原表一致。","",
         "[逐阈值和逐种子](ap_by_iou.csv) · [配对分解](ap_partition.csv) · [程序](../scripts/ap_components.py) · [原始交叉消融及区间](完整交叉消融.md)","",
         "## 读表方法","",
         "对每个类别和每个 IoU 阈值，将 NMS 后、置信度门槛 0.001 所保留预测的匹配状态固定。先移除被忽略项。设实际分数为 A，把已有二元正确序列的所有正确项前移、其他项后置，用同一积分算法得到 U。原排序距此上限的差额为 U−A。相同正确数下，前移正确项不会减少任一已达召回点的精度上包络。","",
         "表中各行都是右边模型减左边模型，单位 pp。总变化 = 正确数项 + 排序项，其中正确数项为 ΔU，排序项为 −Δ(U−A)。两段各覆盖五个 IoU 阈值，取平均才是十档差值。按未舍入数据相加。","",
         "正确数项仍可能受定位、漏检、分类、NMS、置信度门槛和原匹配顺序共同影响。排序项也会随匹配变化。分解时只调整已匹配标签的次序，无法估计实际重新打分能带来的增益。没有用真值生成可部署的分数。","",
         f"对长度 1–8 的 {n} 个二元序列穷举检查给定长度和正确数时的积分上界。全类先按有效类别等权，分组按真值数加权。本项是事后解释，不独立检验显著性。",""]
    def fmt(x):
        return f"{x:+.2f}" if abs(x)>=.005 else "0.00"
    for ds in ("neu","gc10"):
        out += ["## "+ds.upper(),""]
        for metric in METRICS:
            out += ["### "+METRICS[metric],"",
                    "| 变化 | 十档 ΔAP | 正确数项 | 排序项 | ΔAP 50–70 | ΔAP 75–95 |",
                    "|---|---:|---:|---:|---:|---:|"]
            for x,y,label in PAIRS:
                a,b,c=[r for r in result if r["dataset"]==ds and r["group"]==metric and r["baseline"]==x and r["variant"]==y]
                out.append("| "+label+" | "+" | ".join(map(fmt,(a["delta"],a["matched_count_part"],a["rank_part"],b["delta"],c["delta"])))+" |")
            out.append("")
    (REPORT/"正确匹配与排序.md").write_text("\n".join(out),"utf-8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify",action="store_true")
    verify=ap.parse_args().verify
    n=test()
    d,raw=collect()
    contrasts=compare(d)
    persist("ap_by_iou",raw,verify)
    persist("ap_partition",contrasts,verify)
    if not verify:
        write_doc(contrasts,n)
    print(f"Replayed {len(raw)} threshold scores, {len(contrasts)} paired partitions and {n} binary sequences")
