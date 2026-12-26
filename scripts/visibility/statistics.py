"""Recompute development scores and paired intervals from stored post-NMS predictions."""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean

from scripts.bootstrap import bootstrap_counts, paired_curves, correct_family, describe_difference, N_BOOT
from scripts.metrics import load_run, summarize, DOMINANT, groups, match, localization
from scripts.ap_components import point
from scripts.focus_review import replay
from scripts.visibility.gate import ROOT, RUNS, REPORT, LOCK, SEEDS, DATA, VARIANTS, status, digest, read_json
import numpy as np

TITLES={"axis":"长轴视野约束","core":"只保中心","noexpand":"长轴视野，无 Span","full":"长轴视野，原版",
        "r0":"R0","fullspan":"R0 + Span","direct":"D","dspan":"D + Span"}
NAMES={"slender":"细长","all":"总体","other":"其余","macro9":"去轧制凹坑","without":"细长去主导类",
       "map75":"细长 AP75","r50":"细长 R50"}
REFERENCES=("r0","dspan","direct","fullspan")
MAIN=("slender","all")


def save(path,data,verify):
    if verify:
        assert path.read_bytes()==data,path
    else:
        path.write_bytes(data)


def table(filename,items,verify,folder=REPORT):
    stream=io.StringIO(newline="")
    builder=csv.DictWriter(stream,fieldnames=list(items[0]))
    builder.writeheader()
    builder.writerows(items)
    save(folder/filename,stream.getvalue().encode("utf-8-sig"),verify)


def ident(ds,v,s):
    return f"{ds}_{v}_s{s}" if v in REFERENCES else f"vc_{ds}_{v}_s{s}"


def paired(x):
    if np.isfinite(x).all():
        return describe_difference(x)
    z=x.mean(0)
    assert np.isfinite(z[0])
    good=z[1:][np.isfinite(z[1:])]*100
    return dict(delta_pp=float(z[0]*100),seed_deltas_pp=list((x[:,0]*100).astype(float)),
                ci95_pp=np.percentile(good,[2.5,97.5]).tolist(),n_valid=len(good))


def coordinates(run):
    return [(f["name"],f["targets"],f["truth"],f["source"],f["size"],f["shape"]) for f in run["frames"]]


def detect(run):
    matched=localization(run,"slender")
    outcome={}
    for f in run["frames"]:
        mask=groups(f)["slender"]
        ids=match(f,mask,run["iou_thresholds"])
        bound=np.asarray(f["scores"])>=.25
        for j in np.flatnonzero(mask):
            key=f["name"],int(j)
            true_mask=ids==j
            cls,xc,yc,w,h=f["targets"][j]
            row=dict(image=key[0],ordinal=key[1]+1,cls=run["names"][int(cls)],ratio=max(w,h)/min(w,h),
                     width=w,height=h,origin_x=xc,origin_y=yc,axis="x" if w>h else "y",long_group=int(groups(f)["rescued"][j]),
                     t50=int(true_mask[bound,0].sum()),t75=int(true_mask[bound,5].sum()),
                     full_hits=int(true_mask.sum()),matched=int(matched[key] is not None))
            assert row["t50"] in (0,1) and row["t75"] in (0,1)
            for field in ("confidence","iou","short_center","short_length","long_center","long_length","coverage"):
                row[field]=None if matched[key] is None else float(matched[key][field])
            outcome[key]=row
    return outcome


def review_data(ds,methods,longform,each,by_target,curves_by_seed,*,run_name=ident,main="axis",extra=()):
    base=load_run(run_name(ds,"r0",42))
    parameters=bootstrap_counts(base)
    expected=coordinates(base)
    common={}
    summary={}
    response={}
    for v in methods:
        by_seed=[]
        measures=[]
        for s in SEEDS:
            n=run_name(ds,v,s)
            saved=load_run(n)
            folder=RUNS/n
            source=read_json(folder/"record.json")
            metrics=read_json(folder/"validation/metrics.json")
            assert len(saved["frames"])==dict(neu=144,gc10=230)[ds] and coordinates(saved)==expected
            assert saved["seed"]==s and saved["names"]==base["names"] and source["spec"]["dataset"]==ds
            assert saved["script_sha256"]==digest(ROOT/"scripts/evaluate.py")
            assert json.loads(json.dumps(summarize(saved),allow_nan=False))==metrics
            assert source["best_sha256"]==saved["sha256"]==metrics["sha256"]
            assert all(saved["arguments"][k]==base["arguments"][k] for k in base["arguments"] if k!="model")
            stats=metrics["groups"]
            aligned={}
            for tag in ("all","other"):
                part,_=paired_curves(saved,tag,parameters)
                aligned.update(part)
            ap,hits,overall,count=replay(saved,stats,parameters)
            selected=np.asarray([c!=DOMINANT[ds] for c in saved["names"]])
            totals=count.sum(1)
            aligned["slender"]=(ap*count).sum(1)/totals
            valid=count[:,selected].sum(1)
            aligned["without"]=np.divide((ap*count)[:,selected].sum(1),valid,
                                         out=np.full_like(valid,np.nan),where=valid>0)
            check_metrics={"all":stats["all"]["macro_ap"],"slender":stats["slender"]["weighted_ap"],
                           "other":stats["other"]["weighted_ap"],"without":stats["slender"]["without_dominant"]}
            if ds=="gc10":
                check_metrics["macro9"]=stats["all"]["macro9"]
            for k,f in aligned.items():
                assert abs(f[0]-check_metrics[k])<1e-9
            check_metrics.update(map75=stats["slender"]["weighted_ap75"],r50=stats["slender"]["r50"])
            each.append(dict(name=n,dataset=ds,variant=v,seed=s,**{k:100*check_metrics.get(k,0) if k in check_metrics else None for k in NAMES},
                             frames=len(saved["frames"]),predictions=sum(len(f["scores"]) for f in saved["frames"]),
                             parameters=read_json(folder/"transfer.json")["parameters"],
                             initial=read_json(folder/"transfer.json")["initial_state_sha256"],
                             best=source["best_sha256"],last=source["last_sha256"],
                             validation=digest(folder/"validation/predictions.json.gz")))
            cases=detect(saved)
            assert sum(row["t50"] for row in cases.values())==sum(hits[:,0])==stats["slender"]["tp_at_025"]
            assert sum(row["t75"] for row in cases.values())==sum(hits[:,1])
            by_target.extend(dict(dataset=ds,seed=s,variant=v,**r) for r in cases.values())
            if v=="r0":
                common[s]=set(cases)
            assert common[s]==set(cases)
            shifts={}
            for tag in ("all","slender","other"):
                curve,correct=point(saved,tag)
                assert abs(curve[:,0].mean()-100*check_metrics[tag])<1e-7
                shifts[tag]=curve
                for j,(obs,ideal) in enumerate(curve):
                    curves_by_seed.append(dict(name=n,dataset=ds,seed=s,variant=v,group=tag,iou=50+5*j,correct=int(correct[j]),
                                               ap=obs,upper=ideal,ordering_gap=ideal-obs))
            measures.append(check_metrics)
            by_seed.append(dict(aligned=aligned,ap=ap,overall=overall,hits=hits,shifts=shifts))
        summary[v]={k:100*mean(z[k] for z in measures) for k in measures[0]}
        response[v]=dict(aligned={k:np.stack([r["aligned"][k] for r in by_seed]) for k in aligned},
                         ap=np.stack([r["ap"] for r in by_seed]),hits=np.stack([r["hits"] for r in by_seed]),
                         overall=np.stack([r["overall"] for r in by_seed]),shifts={k:np.stack([r["shifts"][k] for r in by_seed]) for k in shifts})
        print("Replayed",ds,v,"3 seeds",round(summary[v]["all"],4),round(summary[v]["slender"],4),flush=True)
    links=[(main,y) for y in methods if y!=main]
    links.extend((x,y) for x,y in extra if x in methods and y in methods)
    links.extend((v,"dspan" if v=="core" else "direct" if v=="noexpand" else "r0")
                 for v in methods if v in ("core","noexpand","full"))
    paired_out={}
    for v,ref in links:
        label=v+"-"+ref
        x,y=response[v],response[ref]
        diff={k:paired(x["aligned"][k]-y["aligned"][k]) for k in x["aligned"]}
        for k in diff:
            assert abs(diff[k]["delta_pp"]-summary[v][k]+summary[ref][k])<1e-7
        partition={}
        for k in x["shifts"]:
            delta=x["shifts"][k]-y["shifts"][k]
            a,u=delta.mean(axis=(0,1))
            assert abs(a-diff[k]["delta_pp"])<1e-7
            partition[k]=dict(overall=a,correct=u,ranking=a-u,low=delta[:,:5,0].mean(),high=delta[:,5:,0].mean())
        weighted=0
        for j,c in enumerate(base["names"]):
            cnt=int(count[0,j])
            apdiff=(x["ap"][:,:,j]-y["ap"][:,:,j]).mean(axis=0)*100
            incidence=count[:,j]>0
            good=apdiff[1:][incidence[1:]]
            bounds=np.percentile(good,[2.5,97.5]) if len(good) else (None,None)
            z=apdiff[0]*cnt/totals[0]
            weighted+=z
            longform.append(dict(dataset=ds,variant=v,reference=ref,cls=c,n=cnt,
                             all_ap_delta=100*(x["overall"][:,j]-y["overall"][:,j]).mean(),
                             slender_ap_delta=apdiff[0] if cnt else None,lo=bounds[0],hi=bounds[1],valid=len(good),
                             contribution=z,tp50_orig=int(y["hits"][:,j,0].sum()),tp50_new=int(x["hits"][:,j,0].sum()),
                             tp75_orig=int(y["hits"][:,j,1].sum()),tp75_new=int(x["hits"][:,j,1].sum())))
        assert abs(weighted-diff["slender"]["delta_pp"])<1e-7
        paired_out[label]=dict(paired=diff,attribution=partition)
    primary=paired_out[main+"-r0"]["paired"]
    return dict(means=summary,contrasts=paired_out,main_pass=primary["slender"]["delta_pp"]>0 and
                primary["all"]["delta_pp"]>=0)


def label(x):
    lo,hi=x["ci95_pp"]
    return f"{x['delta_pp']:+.3f} [{lo:+.2f}, {hi:+.2f}]"


def render(study,classes,each):
    lines=["# 长轴视野约束的检测结果","",{"stop_neu":"NEU 三个种子完成后，两个精度条件没有同时达到。按预设不开展 GC10 新训练和额外实训消融。",
          "stop_gc10":"NEU 的两个均值过线，GC10 未能同时达到。按预设结束，不开展额外实训消融。",
          "complete":"两库精度均值过线，后续对照训练已完成。需另看相同增强原版、中心约束、去掉 Span 的结果和各自区间。"}[study["outcome"]],"",
           "只用本项目开发验证集。以下均为相同训练种子 42、43、44 的配对结果。AR≥4 组按类别真值数加权。总体为全类宏平均 mAP50–95。其余、去主导类与逐类值仅用于解释。每库独立要求细长提高、总体不降，按未舍入平均差判断。","",
           "[研究预设](研究预设.md) · [分组依据](训练图复核.md) · [源文件摘要](study_lock.json) · [逐种子](runs.csv) · [区间及分解](results.json) · [类别](classes.csv) · [逐框](targets.csv) · [阈值](iou.csv)"]
    for ds,data in study["datasets"].items():
        lines+=["",f"## {ds.upper()}　开发验证", "",
                "| 模型 | 细长 | 总体 | 其余 | 细长 AP75 | 细长 R50 | 细长去主导类 |"+(" 去轧制凹坑总体 |" if ds=="gc10" else ""),
                "|---|---:|---:|---:|---:|---:|---:|"+("---:|" if ds=="gc10" else "")]
        for v,vals in data["means"].items():
            keys=["slender","all","other","map75","r50","without"]+(["macro9"] if ds=="gc10" else [])
            lines.append(f"| {TITLES[v]} | "+" | ".join(f"{vals[k]:.3f}" for k in keys)+" |")
        lines+=["","上表为百分数。去主导类指 "+DOMINANT[ds]+"，剔除后按余下真值数重新加权。R50 用置信度 0.25、IoU 0.50。主表 AP 从置信度 0.001 的保留预测重算。","",
                "| 长轴视野约束减参照，pp | 细长及 95% 区间 | 总体及 95% 区间 | 其余及 95% 区间 | 细长去主导类及 95% 区间 |",
                "|---|---:|---:|---:|---:|"]
        for v in data["means"]:
            if v=="axis":
                continue
            p=data["contrasts"]["axis-"+v]["paired"]
            lines.append(f"| {TITLES[v]} | "+" | ".join(label(p[k]) for k in ("slender","all","other","without"))+" |")
        lines+=["","| 相对 R0 | 42 | 43 | 44 | 平均，pp | Holm 双侧尾率 |","|---|---:|---:|---:|---:|---:|"]
        for k in MAIN:
            r=data["contrasts"]["axis-r0"]["paired"][k]
            holm=f"{r['holm']:.5f}" if "holm" in r else "未完成四项"
            lines.append(f"| {NAMES[k]} | "+" | ".join(f"{v:+.3f}" for v in r["seed_deltas_pp"])+f" | {r['delta_pp']:+.3f} | {holm} |")
        lines+=["","### 细长组相对 R0 的逐类贡献","",
                "| 类别 | 框数 | 组内 AP 差，pp | 对细长差的贡献，pp | 正确数 50 | 正确数 75 |",
                "|---|---:|---:|---:|---:|---:|"]
        for r in sorted((r for r in classes if r["dataset"]==ds and r["variant"]=="axis" and r["reference"]=="r0" and r["n"]),key=lambda r:-r["n"]):
            lines.append(f"| {r['cls']} | {r['n']} | {r['slender_ap_delta']:+.3f} | {r['contribution']:+.3f} | {r['tp50_orig']} → {r['tp50_new']} | {r['tp75_orig']} → {r['tp75_new']} |")
        lines+=["","正确数按同一真值三种子累计。两列分别用 IoU 0.50 和 0.75，均要求置信度不低于 0.25。另对预测的全部匹配序列重排，正确项置于最前，其余在后。两模型重排所得 AP 上限之差为正确数项，实际差值扣除该项后为排序项。两者相加得到总差，均为事后描述。","",
                "| 细长组，模型减参照 | 正确数项 | 排序项 | IoU 50–70 均值差 | IoU 75–95 均值差 |",
                "|---|---:|---:|---:|---:|"]
        for k,entry in data["contrasts"].items():
            v,ref=k.split("-")
            r=entry["attribution"]["slender"]
            lines.append(f"| {TITLES[v]} 减 {TITLES[ref]} | "+" | ".join(f"{r[z]:+.3f}" for z in ("correct","ranking","low","high"))+" |")
        lines+=["","### 每次训练记录","",
                "| 训练名 | 最佳轮 | 训练秒数 | 保护首图次数 | 完整细长 / 原细长 | 首图外保留框 | 回归解码 |",
                "|---|---:|---:|---:|---:|---:|---|"]
        for r in study["trials"]:
            if r["dataset"]!=ds:
                continue
            a=r["exposed"]
            lines.append(f"| {r['name']} | {r['best_epoch']} | {r['seconds']:.1f} | {int(a['calls'])} | {int(a['thin_full'])} / {int(a['native_thin'])} | {int(a['other_tiles_kept'])} | {r['decoder']} |")
    lines+=["","每轮首图与其他拼块按可见框计数，重复出现不会增加独立训练实例数。90 轮启用几何约束，最后 10 轮按原配方关闭拼图。教师与投影权重均未使用。按图或来源代理同步重采样 5,000 次。区间仅反映开发验证样本构成，无法消除训练随机性和复用验证集带来的不确定性。未访问测试集和 CR7。"]
    return "\n".join(lines)+"\n"


def run(verify,preview=False):
    st=status(live=False)
    if not preview:
        assert st["result"] in ("complete","stop_neu","stop_gc10")
    out=dict(lock=digest(LOCK),outcome=st["result"],script=digest(Path(__file__)),datasets={},trials=[])
    classes,each,targets,thresholds=[],[],[],[]
    for ds in DATA:
        methods=[v for v in VARIANTS if len([r for r in st["completed"] if r["dataset"]==ds and r["variant"]==v])==3]
        if not methods:
            continue
        out["datasets"][ds]=review_data(ds,[*REFERENCES,*methods],classes,each,targets,thresholds)
        for k in MAIN:
            assert abs(out["datasets"][ds]["contrasts"]["axis-r0"]["paired"][k]["delta_pp"]-st["means"][ds+"_axis"][k])<1e-7
    if preview:
        print("Interim readout",st["means"],flush=True)
        return
    if len(out["datasets"])==2:
        correct_family([out["datasets"][ds]["contrasts"]["axis-r0"]["paired"][k] for ds in DATA for k in MAIN])
    for r in st["completed"]:
        n=r["name"]
        a=read_json(RUNS/n/"crop_audit.json")
        out["trials"].append(dict(name=n,dataset=r["dataset"],seed=r["seed"],variant=r["variant"],
                                 best_epoch=a["best_epoch"],seconds=a["train_csv_s"],exposed=a["exposed"],
                                 decoder=a["weights"]["best"]["decoder"],parameters=a["weights"]["best"]["parameters"],
                                 frames=a["frames"],predictions=a["predictions"],audit=digest(RUNS/n/"crop_audit.json")))
    for file,rows in (("classes.csv",classes),("runs.csv",each),("targets.csv",targets),("iou.csv",thresholds)):
        table(file,rows,verify)
    out["totals"]=dict(training=len(out["trials"]),epochs=100*len(out["trials"]),
                       frames=sum(r["frames"] for r in out["trials"]),predictions=sum(r["predictions"] for r in out["trials"]),
                       seconds=sum(r["seconds"] for r in out["trials"]))
    save(REPORT/"results.json",(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8"),verify)
    save(REPORT/"实训结果.md",render(out,classes,each).encode("utf-8"),verify)
    print(out["outcome"],out["totals"],st["means"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["preview","write","verify"])
    opt=p.parse_args()
    run(opt.mode=="verify",opt.mode=="preview")
