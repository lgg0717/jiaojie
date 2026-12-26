"""Report the NEU resource decision, never launch training or rewrite a study gate."""
import argparse,importlib,json,statistics
from pathlib import Path
from scripts.stability.inventory import ROOT,RUNS,REPORT,sha,read
POLICY=REPORT/"complement/算力决策.md"
SEEDS=(42,43,44)
def score(name):
    path=RUNS/name
    h=read(path/"record.json")
    a=read(path/"validation/metrics.json")
    assert h["status"]=="completed" and a["name"]==name
    assert sha(path/"weights/best.pt")==h["best_sha256"]==a["sha256"]
    g=a["groups"]
    assert g["slender"]["n"]==64 and g["all"]["n"]==331
    return [100*g["slender"]["weighted_ap"],100*g["all"]["macro_ap"]]

def summarize(stage,arm,reference="tv_neu_isotropic_s{}"):
    gate=importlib.import_module(f"scripts.{stage}.gate")
    st=gate.status()
    rows=[x for x in st["completed"] if x["variant"]==arm and x["dataset"]=="neu"]
    assert [r["seed"] for r in rows]==list(SEEDS)
    names={k:[base.format(s) for s in SEEDS] for k,base in
           (("R0","neu_r0_s{}"),("已提交","tv_neu_joint_s{}"),("普通迁移","tv_neu_isotropic_s{}"),
            ("双编码","cp_neu_shared_s{}"))}
    names["本次"]=[r["name"] for r in rows]
    metrics={n:score(n) for n in {n for v in names.values() for n in v}}
    own=[metrics[n] for n in names["本次"]]
    mean=statistics.mean
    effects={}
    for k,v in names.items():
        if k=="本次":continue
        diffs=[[m-t for m,t in zip(a,metrics[n],strict=True)] for a,n in zip(own,v,strict=True)]
        av=list(map(mean,zip(*diffs,strict=True)))
        loo=[[mean(c for j,c in enumerate(g) if i!=j) for g in zip(*diffs,strict=True)] for i in range(3)]
        effects[k]=dict(paired=diffs,average=av,leave_one_out=loo,min_thin=min(r[0] for r in loo))
    base=effects["R0"]
    budget=all(r["budget"] for r in rows)
    slim,overall=base["average"]
    primary=bool(slim>0 and overall>=0 and budget)
    references=all(effects[k]["average"][0]>0 for k in ("普通迁移","已提交"))
    registered=st["result"]!="stop_neu"
    practical=primary and registered and references and slim>=1.0 and base["min_thin"]>0
    return dict(dataset="neu",stage=stage,arm=arm,reference=reference,sets=names,values=metrics,
                effects=effects,budget=budget,means_and_cost=primary,registered=registered,
                compare=references,advance=practical,
                checks={p.relative_to(ROOT).as_posix():sha(p) for p in
                    [POLICY,Path(__file__),gate.LOCK,*(RUNS/n/"validation/metrics.json" for n in metrics),
                     *(RUNS/n/(stage+"_audit.json") for n in names["本次"])]})

def run(stage,arm,mode,reference):
    a=summarize(stage,arm,reference)
    effects=a["effects"]
    status=lambda x:"满足" if x else "未满足"
    lines=["# NEU 的精度与投入决定","",
           "[本次实验登记](研究预设.md) · [后续投入标准](../complement/算力决策.md) · [逐项未舍入结果](NEU_decision.json)","",
           "下表列三种子细长 AP50–95 配对差，最后一列为全类宏平均 mAP50–95 配对差。单位为百分点。删一最小值依次删去每枚种子，计算其余两次的均值，再取最小值。","",
           "|参照|42|43|44|细长均差|删一最小值|总体均差|","|---|---:|---:|---:|---:|---:|---:|"]
    seen={}
    for k,v in effects.items():
        ids=tuple(a["sets"][k])
        if ids in seen:
            lines[seen[ids]]=lines[seen[ids]].replace("|",f"|{k} / ",1)
            continue
        seen[ids]=len(lines)
        lines.append(f"|{k}|"+"|".join(f"{x:+.5f}" for x in
             [*(r[0] for r in v["paired"]),v["average"][0],v["min_thin"],v["average"][1]])+"|")
    lines+=["",f"NEU 均值和两项轻量指标{status(a['means_and_cost'])}基础验收。原实验的 NEU 过线要求{status(a['registered'])}。"]
    lines+=["","后续算力投向 GC10 主组。" if a["advance"] else "停止为这一候选追加后续库和消融，保留本库实训。","",
            "普通迁移和已提交版从全宽跨度开始，这里从 R0 开始，历史差额包括起点差别。主项关闭需要同一路径的原生影子模型。投入标准与统计结论分开。三枚种子共享同一开发划分，稳定性还需结合按验证来源配对的区间与类别贡献检查。"]
    print(stage,a["advance"],effects["R0"]["average"],effects["R0"]["min_thin"],effects["普通迁移"]["average"],flush=True)
    if mode=="preview":return
    for f,text in (("NEU_decision.json",json.dumps(a,ensure_ascii=False,indent=2,sort_keys=True)+"\n"),("NEU投入决定.md","\n".join(lines)+"\n")):
        path=REPORT/stage/f
        if mode=="write":
            with path.open("xb") as h:h.write(text.encode("utf8"))
        else:assert path.read_bytes()==text.encode("utf8")
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("arm")
    parser.add_argument("mode",choices=["preview","write","verify"])
    parser.add_argument("--reference",default="tv_neu_isotropic_s{}")
    run(**vars(parser.parse_args()))
