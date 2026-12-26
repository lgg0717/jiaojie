"""Audit the supplementary NEU R0 seeds and retain each 5000-draw validation curve."""
import sys,io
from pathlib import Path
import numpy as np
from scripts.sensitivity.joint import (ROOT,RUNS,js,sha,ROLES,FIVE,SEED,DRAW,N_BOOT,check_out,measure,
                                       compare,serial)
from scripts.sensitivity.r0_mean import csvout
from scripts.sensitivity.last import checked_row
from scripts.status import history, METRIC
BASE=ROOT/"reports/protocol"
CACHE=RUNS/"protocol"

def close(a):return f"[{a[0]:.3f}, {a[1]:.3f}]"
def markdown(report,rows):
    s=report["summary"]["best"];x=s["slender"];y=s["all"]
    a=report["summary"]["last"]
    p=x["scores"];shift=p[2]-np.mean(p[:2])
    lines=["# NEU 原版五种子实测","",
       "[判定预设](R0五种子比较预设.md) · [诊断表](../sensitivity/r0_mean_reference.md) · [逐次明细](r0_readouts.csv) · [区间与证据](r0_stats.json)","",
       f"**s44 是较高的一次，不能据此剔除。** 细长 AP 为 {p[2]:.3f}%，五次中第二高。s45 为 {p[3]:.3f}%，超过 s44 共 {p[3]-p[2]:.3f} 点。s44 比前两次均值高 {shift:.3f} 点，比五次均值高 {p[2]-x['mean']:.3f} 点，约 {(p[2]-x['mean'])/x['sd']:.3f} 个样本标准差。五次中全类最低是 s44。种子数量很少，不能凭此判定波动的总体分布或特定原因。","",
       f"原版按细长计算的种子样本标准差为 **{x['sd']:.6f} 点**。同口径提高 1.000 点低于此值。下一候选的均值层面要求为细长至少 {x['mean']+x['sd']:.6f}%，全类至少 {y['mean']:.6f}%。实际比较读取未舍入值。一个标准差用于衡量实际幅度，区间另报。","",
       "## 复评明细","",
       "单位为 %。最佳轮由训练记录中全类 mAP50–95 最大值定位，独立复评从 best.pt 或 last.pt 读取。训练日志的数值不替代复评分数。","",
       "|种子|最佳轮|最佳细长|最佳全类|100 轮细长|100 轮全类|训练耗时（秒）|","|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:lines.append("|{seed}|{best_epoch}|{best_slender:.4f}|{best_all:.4f}|{last_slender:.4f}|{last_all:.4f}|{seconds:.2f}|".format(**r))
    lines+=["","## 均值、训练波动与来源差异","",
     "均值和区间用 %，样本标准差用百分点。小样本经验重采样，未校正反复使用验证集开发与挑选轮次的偏差。区间对应原版本身的均值，候选减原版的差异须另行联合重算。","",
     "|权重|指标|均值|样本标准差|仅来源 95%|仅种子 95%|来源和种子 95%|","|---|---|---:|---:|---|---|---|"]
    for k,tag in (("best","最佳"),("last","末轮")):
        for m,title in (("slender","细长"),("all","六类")):
            d=report["summary"][k][m]
            lines.append(f"|{tag}|{title}|{d['mean']:.6f}|{d['sd']:.6f}|{close(d['source95'])}|{close(d['seed95'])}|{close(d['joint95'])}|")
    lines+=["",f"五次最佳相对末轮均值的细长差为 {x['mean']-a['slender']['mean']:+.3f} 点，全类差为 {y['mean']-a['all']['mean']:+.3f} 点。差值同时含选轮与训练阶段差异，不能把它全归为挑选偏差。","",
     "## 核验范围","",
     "原有 s42–44 保留，新增 s45、s46 各 100 轮。只读工程的 NEU train 和 val。训练尺寸 640，独立复评为 672×672、FP32、同一 144 张验证图、331 个框，其中 64 个按原图 AR≥4 分组。细长按组内各类框数加权，全类为六类宏平均。复评比对训练与验证划分摘要、权重哈希、每图标注身份、原始预测和 AP 重算。两次新训练均沿用原始配置，未使用历史参数清单作为入口。",
     "",f"每次从 144 个来源抽取 144 次，同一次抽取对全部模型共用。五个基线训练种子独立于来源抽取，有放回取 5 次。各模型每次重新算 AP 后再按种子求均值，5,000 次的 2.5% 和 97.5% 分位数给出区间。缺类、随机数和脚本摘要见 JSON。种子标准差用 n−1 作分母。"]
    return ("\n".join(lines)+"\n").encode()
def run(mode):
    assert mode in ("write","verify","preview")
    records=[];rows=[];curves={k:[] for k in ROLES}
    spec0=None
    for seed in FIVE:
        name=f"neu_r0_s{seed}"
        f=RUNS/name
        r=checked_row(f,verify=True);rec=js(f/"record.json");spec=rec["spec"];h=history(f)
        assert r["stage"]=="validated" and r["resumes"]==0 and len(h)==rec["epochs"]==100
        assert [int(a["epoch"])for a in h]==list(range(1,101))
        if spec0 is None:spec0=spec
        assert all(spec[k]==spec0[k]for k in ("dataset","loss","architecture","recipe","splits","pretrained"))
        assert abs(max(float(t[METRIC])for t in h)-rec["best_fitness"])<1.e-5
        row=dict(seed=seed,best_epoch=r["csv_last_max_epoch"],seconds=r["csv_seconds"],training_code=sha(f/"record.json"),training_curve=sha(f/"results.csv"))
        for k in ROLES:
            a,info=measure(name,k)
            curves[k].append(a);records.append(info)
            for metric in ("slender","all","pred_count","weight"):row[k+"_"+metric]=info[metric]
            print(seed,k,info["slender"],info["all"],flush=True)
        rows.append(row)
    stats=dict(role="NEU R0 development",source_rng=SEED,seed_rng=DRAW,N=N_BOOT,seeds=FIVE,summary={},records=records,
            code={p:sha(ROOT/p) for p in ("scripts/sensitivity/baseline.py","scripts/sensitivity/joint.py","scripts/sensitivity/last.py",
            "scripts/sensitivity/r0_mean.py","scripts/r0_extra.py","scripts/metrics.py","scripts/evaluate.py","scripts/bootstrap.py","scripts/last_checkpoint.py")})
    for k in ROLES:
        a=np.stack(curves[k]);summary=compare(a);buf=io.BytesIO()
        np.save(buf,a,allow_pickle=False)
        path=CACHE/f"neu_r0_{k}.npy"
        check_out(path,buf.getvalue(),mode)
        if mode!="preview":summary["cache"]=sha(path)
        stats["summary"][k]=summary
    check_out(BASE/"r0_readouts.csv",csvout(rows),mode)
    check_out(BASE/"r0_stats.json",serial(stats),mode)
    check_out(BASE/"五种子实测.md",markdown(stats,rows),mode)
    print(mode,"baseline",stats["summary"]["best"]["slender"]["joint95"],flush=True)
if __name__=="__main__":
    run(*sys.argv[1:])
