"""Rebuild all registered arm differences from saved development predictions without new inference."""
import argparse
from pathlib import Path
import json
from statistics import mean

from scripts.exposure.gate import (ROOT,RUNS,REPORT,LOCK,MODES,DATA,SEEDS,status,read_json,
                                   digest,history,reference)
from scripts.visibility.statistics import (table,save,review_data,label,correct_family,NAMES,MAIN,DOMINANT)
from scripts.subspace.diagnose import BASE

REFERENCE=("r0","fullspan","isotropic","joint","plain","oldlong","dual")
LABELS={"dual":"双编码投影","excess":"短边超额代价累积","oldlong":"旧长轴蒸馏","joint":"旧短轴蒸馏","plain":"无迁移","intact":"同监督全宽",
        "ordinary":"原编码与短向迁移","isotropic":"普通特征迁移","r0":"原版 R0","fullspan":"未压缩 R0 + Span"}
def ident(ds,v,s):
    if v in ("r0","fullspan"):
        return reference(ds,v,s)
    if v=="dual":return f"cp_{ds}_shared_s{s}"
    if v in REFERENCE:
        z="along" if v=="oldlong" else v
        return f"tv_{ds}_{z}_s{s}"
    assert v in MODES
    return f"xp_{ds}_{v}_s{s}"


def pct(x):
    return f"{x:.3f}%"


def draw(result,classes):
    header={"stop_neu":"NEU 未达到本轮全部筛选目标，本次未进入 GC10，也未训练新消融。具体差值和未通过项见各参照表。",
            "stop_gc10":"NEU 通过，GC10 未达到本轮全部筛选目标。本方法已停止，未追加控制训练。",
            "complete":"完整方案两库均值与结构开销均满足项目判据。额外的同训练预算和针对性消融按预设执行。论文需单独判断各项差异与精度区间。"}[result["outcome"]]
    lines=["# 短边超额代价累积的实训结果","",f"**{header}**","",
        "每库以本项目原配方、同种子 100 轮原版 R0 最佳权重为参照。两项精度的差值分别是原图 AR≥4 组内按真值数加权 AP50–95 和全类宏平均 mAP50–95。未舍入的三种子平均差用于判定。训练成本另列，新方法使用同种子原版 R0 的 100 轮最佳权重作为唯一教师和压缩来源。学生恢复时启用 P4 跨度编码，另训 60 轮。只在参数读出时按短边超额代价加权，同一轮各个优化步在同一路径上。双编码投影是使用两份教师的历史参照。普通蒸馏、旧短向与旧长向、无迁移均复用已有结果。未压缩 R0 + Span 在主表显示其 100 轮中的最佳权重。","",
        "[预设](研究预设.md) · [冻结摘要](study_lock.json) · [依据与近邻](动机.md) · [模型读数](runs.csv) · [区间与分解](results.json) · [按类别](classes.csv) · [按标注](targets.csv) · [按 IoU](iou.csv)",""]
    for ds,r in result["datasets"].items():
        lines.extend([f"## {ds.upper()}　开发验证","",
               "| 配置 | 细长 | 总体 | 其余 | 细长 AP75 | 细长 R50 | 细长去主导类 |"+(" 总体去轧制凹坑 |" if ds=="gc10" else ""),
               "|---|---:|---:|---:|---:|---:|---:|"+("---:|" if ds=="gc10" else "")])
        for v,row in r["means"].items():
            keys=["slender","all","other","map75","r50","without"]+(["macro9"] if ds=="gc10" else [])
            lines.append(f"| {LABELS[v]} | "+" | ".join(pct(row[k]) for k in keys)+" |")
        lines+=["",f"主导类别为 {DOMINANT[ds]}。去主导类后按其余细长框数重新加权。R50 要求置信度 ≥0.25。AP 从 0.001 起全部保留预测重算。","",
               "| 两模型差，pp | 细长，95% 区间 | 总体，95% 区间 | 其余，95% 区间 | 细长去主导类，95% 区间 |",
               "|---|---:|---:|---:|---:|"]
        for key,val in r["contrasts"].items():
            a,b=key.split("-")
            lines.append(f"| {LABELS[a]} 减 {LABELS[b]} | "+" | ".join(label(val["paired"][k]) for k in ("slender","all","other","without"))+" |")
        lines+=["","### 完整方法相对 R0 的逐种子差额","",
                "| 指标 | 42 | 43 | 44 | 三种子均值，pp | Holm 双侧尾率 |","|---|---:|---:|---:|---:|---:|"]
        z=r["contrasts"]["excess-r0"]
        for k in MAIN:
            q=z["paired"][k]
            holm=f"{q['holm']:.5f}" if "holm" in q else "四项不齐"
            lines.append(f"| {NAMES[k]} | "+" | ".join(f"{x:+.4f}" for x in q["seed_deltas_pp"])+f" | {q['delta_pp']:+.4f} | {holm} |")
        lines+=["","### 相对四组参照的稳定性","","每行按 42、43、44 顺序列出差值，最右列是去掉任一种子后的最小两次均差。仅为描述性检查。","",
                "| 对照 | 指标 | 42 | 43 | 44 | 正差次数 | 最小两次均差，pp |","|---|---|---:|---:|---:|---:|---:|"]
        for comp in ("r0","isotropic","joint","dual"):
            for tag in MAIN:
                d=r["contrasts"]["excess-"+comp]["paired"][tag]["seed_deltas_pp"]
                lines.append(f"| {LABELS[comp]} | {NAMES[tag]} | "+" | ".join(f"{a:+.4f}" for a in d)+f" | {sum(a>0 for a in d)} | {mean(sorted(d)[:2]):+.4f} |")
        lines+=["","### 逐类净贡献和正确数","",
                "| 细长类别 | 真值数 | 类内 AP 差，pp | 区间 | 加权贡献，pp | TP50 | TP75 |","|---|---:|---:|---:|---:|---:|---:|"]
        rows=[i for i in classes if i["variant"]=="excess" and i["reference"]=="r0" and i["dataset"]==ds and i["n"]]
        for i in sorted(rows,key=lambda u:-u["n"]):
            lines.append(f"| {i['cls']} | {i['n']} | {i['slender_ap_delta']:+.3f} | [{i['lo']:+.2f}, {i['hi']:+.2f}] | {i['contribution']:+.3f} | {i['tp50_orig']} → {i['tp50_new']} | {i['tp75_orig']} → {i['tp75_new']} |")
        lines+=["","逐类区间跳过重采样后不含该类细长目标的样本，有效重复次数见 classes.csv。正确数在固定置信度 0.25 下分别取 IoU 0.50、0.75，三次重复同一批真值，不能当成独立样本。","",
                "| 细长组差，pp | 正确数项 | 排序项 | 50–70 | 75–95 |","|---|---:|---:|---:|---:|"]
        for key,val in r["contrasts"].items():
            a,b=key.split("-")
            attr=val["attribution"]["slender"]
            lines.append(f"| {LABELS[a]} 减 {LABELS[b]} | "+" | ".join(f"{attr[k]:+.3f}" for k in ("correct","ranking","low","high"))+" |")
        lines+=["","固定每个 IoU 阈值的实际匹配状态，把所有正确项放最前重算 AP 所得上限差为正确数项，实际差扣除上限差为排序项。两项相加得到原始差值，不能将其中一项单独视为可兑现的精度增量。","",
                "### 实训与结构","","| 配置 | 起点 | 最佳轮 / 60 | 参数 | 640 GFLOPs | 降参 | 降计算 | 校准秒 | 训练秒 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for t in result["trials"]:
            if t["dataset"]!=ds:
                continue
            lines.append(f"| {t['name']} | {t['parent']} 最佳 | {t['best_epoch']} | {t['parameters']:,} | {t['ops']/1.e9:.7f} | {t['saved_params']:.4%} | {t['saved_ops']:.4%} | {t['calibration_s']:.1f} | {t['seconds']:.1f} |")
        lines.extend(["","按每份实际保存的最佳、末轮权重重新检查卷积形状、BN 参数、三层检测头、解码与前向。计算量按 640 方形、未融合 THOP MAC×2，Span 另加 51,200 次逐点操作。教师和特征迁移仅用于训练，不计入推理。母模型与恢复时间分开计算。计时取 CSV，母模型、复评、审计另计。初值直接复用，新增校准为零。表内起点仅指学生初始张量的来源，与普通特征迁移的初值和教师均不同。各轮实际损失对应 runs 下的 coverage 文件，详见[独立复核程序](../../scripts/exposure/verify_events.py)。",""])
        if ds=="gc10":
            lines.extend(["GC10 的焊缝线是工艺标志，不能将该类的全部增益解释为真实材料缺陷的改善。另看去焊缝线及按类贡献。",""])
    if result["outcome"]!="complete":
        lines.extend(["## 证据边界","","未达到预设的实质晋级条件，按登记停止。控制状态随主项保留，未使用其验证成绩。各历史参照的教师、初值或损失不同，不能把组合差值全部归给加权。",""])
    else:
        lines+=["## 作用分离","","需另按同一 SGD 路径重放的原生平均、等权和长向读数判断主项效力。历史参照含教师、初值及损失差异。",""]
    lines+=["三种子均值与区间分开。每个库分别以 5,000 次验证图或来源代理的相同抽样重算各方法 AP，再对三组种子等权。区间不涵盖换种子或重复使用开发数据选择研究方向的全部不确定性。本项目本轮没有访问测试集或 CR7。"]
    return "\n".join(lines)+"\n"


def run(mode):
    st=status(live=False)
    if mode!="preview":
        assert st["result"] in ("complete","stop_neu","stop_gc10")
    result=dict(outcome=st["result"],lock=digest(LOCK),processor=digest(Path(__file__)),datasets={},trials=[])
    classes,each,targets,thresholds=[],[],[],[]
    for ds in DATA:
        enabled=[v for v in MODES if sum(i["dataset"]==ds and i["variant"]==v for i in st["completed"])==3]
        if not enabled:
            continue
        item=review_data(ds,[*REFERENCE,*enabled],classes,each,targets,thresholds,run_name=ident,main="excess",
                         extra=(("isotropic","r0"),("joint","r0")))
        result["datasets"][ds]=item
        for k in MAIN:
            s=item["contrasts"]["excess-r0"]["paired"][k]
            assert abs(s["delta_pp"]-st["means"][ds+"_excess"][k])<1.e-7
    if mode=="preview":
        print(st["means"])
        return
    if len(result["datasets"])==2:
        correct_family([result["datasets"][ds]["contrasts"]["excess-r0"]["paired"][k] for ds in DATA for k in MAIN])
    for r in st["completed"]:
        n=r["name"]
        path=RUNS/n/"exposure_audit.json"
        a=read_json(path)
        ds=r["dataset"]
        ref=BASE[ds]
        result["trials"].append(dict(name=n,dataset=ds,seed=r["seed"],variant=r["variant"],audit=digest(path),
              parent=a["parent"],parent_s=float(history(RUNS/a["parent"])[-1]["time"]),parameters=a["parameters"],
              ops=a["ops"],saved_params=1-a["parameters"]/ref[0],saved_ops=1-a["ops"]/ref[1],
              frames=a["frames"],predictions=a["predictions"],seconds=a["train_csv_s"],calibration_s=a["calibration_s"],
              objective=a["objective"],events=a["events"],actual_targets=a["actual_targets"],
              batches=a["batches"],best_epoch=a["best_epoch"],budget=a["budget"]))
    verify=mode=="verify"
    for file,rows in (("classes.csv",classes),("runs.csv",each),("targets.csv",targets),("iou.csv",thresholds)):
        table(file,rows,verify,folder=REPORT)
    result["totals"]=dict(training=len(result["trials"]),epochs=60*len(result["trials"]),**{
        k:sum(r[k] for r in result["trials"]) for k in ("frames","predictions","seconds","calibration_s","batches")})
    save(REPORT/"results.json",(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8"),verify)
    save(REPORT/"实训结果.md",draw(result,classes).encode("utf-8"),verify)
    print(result["outcome"],result["totals"],st["means"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["preview","write","verify"])
    run(p.parse_args().mode)
