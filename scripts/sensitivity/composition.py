"""Decompose differences between baseline seeds. Reads audited metrics, leaves all decisions intact."""
from statistics import mean,stdev
from sys import argv
from scripts.sensitivity.joint import ROOT,RUNS,KEYS,ROLES,FOLDER,FIVE,js,sha,check_out
from scripts.sensitivity.r0_mean import csvout

BASE=ROOT/"reports/protocol"
NAMES={"crazing":"龟裂","patches":"斑块","inclusion":"夹杂","pitted_surface":"麻点",
       "rolled-in_scale":"氧化铁皮压入","scratches":"划痕"}

def run(mode):
    assert mode in ("preview","write","verify")
    r=js(BASE/"r0_stats.json")
    history={(x["name"],x["role"]):x for x in r["records"]}
    assert len(history)==10 and tuple(FIVE)==tuple(range(42,47))
    table=[]; deletions=[]; effects={}
    for role in ROLES:
        frames=[]
        for s in FIVE:
            n=f"neu_r0_s{s}"
            f=RUNS/n/FOLDER[role]/"metrics.json"
            assert sha(f)==history[n,role]["metrics"]
            frames.append(js(f)["groups"])
        for key in KEYS:
            totals=r["summary"][role][key]["scores"]
            assert len(totals)==5
            vectors=[]
            for cls in NAMES:
                vals=[m[key]["classes"][cls] for m in frames]
                count=vals[0]["n"]
                assert all(v["n"]==count for v in vals)
                if not count:continue
                p=count/64 if key=="slender" else 1/6
                scores=[100*v["ap"] for v in vals]
                vectors.append([p*x for x in scores])
                for s,x in zip(FIVE,scores):
                    t=p*(x-mean(scores[:2]))
                    effects[role,key,cls,s]=t
                    table.append(dict(role=role,group=key,category=cls,n=count,seed=s,weight=p,ap=x,
                        contribution_vs_42_43=t,contribution_vs_five=p*(x-mean(scores))))
            assert sum(y["n"] for y in frames[0][key]["classes"].values())==(64 if key=="slender" else 331)
            for i,(col,total) in enumerate(zip(zip(*vectors),totals)):
                assert abs(sum(col)-total)<2.e-10
                keep=[a for j,a in enumerate(totals) if j!=i]
                deletions.append(dict(role=role,group=key,omitted_seed=FIVE[i],mean=mean(keep),sd=stdev(keep),
                                      mean_change=mean(keep)-mean(totals)))
    def show(seq):return "|".join(f"{x:+.3f}" if x is not None else "—"for x in seq)
    entries={c:[effects.get(("best",g,c,s))for g in KEYS for s in (44,45)]for c in NAMES}
    total=[sum(x or 0 for x in group) for group in zip(*entries.values())]
    for k,v in enumerate(total):
        t=r["summary"]["best"][KEYS[k//2]]["scores"]
        assert abs(v-(t[2+k%2]-mean(t[:2])))<2.e-10
    a=entries["inclusion"];b=entries["scratches"];c=entries["pitted_surface"]
    doc=["# NEU 原版五种子复核入口","",
        "[原始复评与统计](五种子实测.md) · [单页图](seed_readout.png) · [打印版](seed_readout.pdf) · [正式预设](R0五种子比较预设.md) · [旧结果敏感性](../sensitivity/r0_mean_reference.md)","",
        "s44 和 s45 的细长 AP 接近，两次高分来自不同类别。两次都保留在 R0 参照中。以下只作分解，不重判旧配置。","",
        f"s44 相对 s42、s43 的均值，细长组变化 {total[0]:+.3f} 个百分点，其中夹杂贡献 {a[0]:+.3f}，划痕 {b[0]:+.3f}。全类得分偏低主要来自麻点，贡献 {c[2]:+.3f}。s45 的细长组变化 {total[1]:+.3f} 个百分点，划痕和夹杂分别贡献 {b[1]:+.3f} 和 {a[1]:+.3f}。","",
        "## 两个高分种子的类别贡献","",
        "每列为该类 AP 相对 s42、s43 平均值的变化乘以固定权重，单位为百分点。只比较双方的 best.pt。细长按 64 个原图长短边之比至少为 4 的目标分摊，全类按六类等权分摊。零真值的类别在细长组没有权重。","",
        "|类别|细长真值|s44 细长贡献|s45 细长贡献|s44 全类贡献|s45 全类贡献|",
        "|---|---:|---:|---:|---:|---:|"]
    for cls,cn in NAMES.items():
        n=frames[0]["slender"]["classes"][cls]["n"]
        doc.append(f"|{cn}|{n}|{show(entries[cls])}|")
    doc.extend([f"|合计|64|{show(total)}|","","[按类明细，含末轮](seed_components.csv) · [删去任一种子后的基线均值与标准差](r0_leave_one.csv) · [逐次权重摘要](r0_readouts.csv)","",
        "## 后续读法","",
        "NEU 原版按五个种子等权，后续候选独立取至少三个种子。主结果按全类选出的最佳权重比较，另报末轮。细长均值须至少达到 52.804792%，全类均值至少达到 50.811175%。程序读取未舍入值，参数量与未融合 640 GFLOPs 分别至少降低 25%。","",
        "5,000 次重复在模型间共用相同来源抽样，两组训练种子分别重采样。差异的联合区间直接从每次的差值取得。先评估实用幅度，再检查细长差异区间是否排除零。总体区间若有负值，保留下降风险说明。删一种子只作诊断。","",
        "## 本机复核","",
        "在项目根目录运行以下核验。需要原训练产物和现有 Python 环境，无需重新训练。","",
        "~~~powershell",
        *[".\\.venv\\python.exe -B -m scripts.sensitivity."+s for s in ("last verify","baseline verify","r0_mean verify","self_check","composition verify")],
        "~~~","",
        "可追溯到[新增基线训练入口](../../scripts/r0_extra.py)、[联合抽样](../../scripts/sensitivity/joint.py)、[新候选比较](../../scripts/sensitivity/decision.py)和[类别分解](../../scripts/sensitivity/composition.py)。以上均为本地 NEU 验证结果，未执行测试集评估。"])
    check_out(BASE/"seed_components.csv",csvout(table),mode)
    check_out(BASE/"r0_leave_one.csv",csvout(deletions),mode)
    check_out(BASE/"README.md",("\n".join(doc)+"\n").encode(),mode)
    print(mode,len(table),len(deletions),total)
if __name__=="__main__":run(*argv[1:])
