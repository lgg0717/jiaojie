"""Attribute changes to elongated steel categories. Reads saved development detections only."""
import argparse
import csv
import io
import json
from pathlib import Path

from scripts.bootstrap import bootstrap_counts, resample_ap, N_BOOT
import numpy as np
from scripts.metrics import load_run, pool, DOMINANT
from scripts.status import RUNS, REPORT, digest, read_json

SEEDS = (42,43,44)
MODELS = {"r0":"R0","fullspan":"R0 + Span","direct":"D","dspan":"D + Span","kd":"训练补偿"}
TRANSFER = {"edge":"跨边迁移","global":"全图迁移","plain":"跨边迁移，无 Span"}
MODELS.update(TRANSFER)
FOCUS = {"neu":("scratches","inclusion"), "gc10":("welding_line",)}


def load(ds, var, seed, checks):
    name = f"{ds}_{var}_s{seed}" if var != "kd" else f"kd_{ds}_dspan_s{seed}"
    if var in TRANSFER:
        name = f"pt_{ds}_{var}_s{seed}"
    folder = RUNS / name
    meta = read_json(folder/"record.json")
    assert meta["status"] == "completed" and meta["epochs"] == (60 if var in TRANSFER else 100)
    p = folder/"validation"
    g = read_json(p/"metrics.json")
    data = load_run(name)
    assert g["name"] == name == data["name"]
    assert g["sha256"] == data["sha256"] == meta["best_sha256"]
    assert data["dataset"] == ds and data["seed"] == seed and data["arguments"]["conf"] == .001
    checks[name] = {f:digest(p/f) for f in ("metrics.json", "predictions.json.gz")}
    signature = [(f["name"],f["source"],f["targets"],f["truth"],f["size"],f["shape"]) for f in data["frames"]]
    return data, g["groups"], signature


def replay(data, stats, counts):
    """For a missing class, record an undefined AP but zero contribution to that resample."""
    raw, images, predicted, conf, status = pool(data, "slender")
    denom = counts @ raw
    n = denom[0].astype(int)
    assert denom.shape[0] == N_BOOT + 1 and np.all(denom.sum(1) > 0)
    ap = np.zeros_like(denom)
    hits = np.zeros((len(n),2),dtype=int)
    for k,c in enumerate(data["names"]):
        sample = stats["slender"]["classes"][c]
        assert n[k] == sample["n"]
        if n[k] == 0:
            assert sample["ap"] is None
            continue
        mask = predicted == k
        st, ids = status[mask], images[mask]
        for column in st.T:
            use = column != -2
            ap[:,k] += resample_ap(column[use] >= 0, ids[use], denom[:,k], counts) / st.shape[1]
        assert abs(ap[0,k] - sample["ap"]) < 1e-9
        hits[k] = (st[conf[mask] >= .25][:,[0,5]] >= 0).sum(0)
        assert abs(hits[k,0]/n[k]-sample["r50"]) < 1e-9
    weights = denom / denom.sum(1)[:,None]
    assert abs(np.dot(ap[0],weights[0]) - stats["slender"]["weighted_ap"]) < 1e-9
    pa = np.array([stats["all"]["classes"][c]["ap"] for c in data["names"]])
    assert abs(pa.mean()-stats["all"]["macro_ap"]) < 1e-9
    return ap, hits, pa, denom


def ci(values, use):
    v = np.array(values)[1:][use[1:]]
    assert np.all(np.isfinite(v))
    if not len(v):
        return [None,None,0]
    return [*map(float, np.percentile(v, [2.5,97.5])), int(len(v))]


def batch(ds, repaired, checks, projected):
    variants = [v for v in MODELS if (v != "kd" or repaired) and (v not in TRANSFER or v in projected)]
    matrices = {}
    for var in variants:
        seq=[]
        for seed in SEEDS:
            raw, g, sig = load(ds,var,seed,checks)
            if var=="r0" and seed==42:
                base = sig
                names = raw["names"]
                counts = bootstrap_counts(raw)
            assert sig == base and raw["names"] == names
            values, hits, a, by_category = replay(raw, g, counts)
            if var=="r0" and seed==42:
                denom = by_category
                n = denom[0].astype(int)
                full_n = [g["all"]["classes"][c]["n"] for c in names]
                assert n.sum() == {"neu":64,"gc10":66}[ds] and min(full_n)>0
            assert np.array_equal(by_category, denom)
            seq.append((values,hits,a))
            del raw
        matrices[var] = tuple(np.stack(part) for part in zip(*seq, strict=True))
    contrasts=[("fullspan","r0"),("direct","r0"),("dspan","r0"),("dspan","direct")]
    if repaired:
        contrasts += [("kd","r0"),("kd","dspan")]
    if "edge" in projected:
        contrasts += [("edge",y) for y in ("r0","fullspan","global","plain") if y in variants]
    rows,totals=[],[]
    weights=denom/denom.sum(1)[:,None]
    for x,y in contrasts:
        a, h, fa = matrices[x]
        b, k, fb = matrices[y]
        pair = 100*(a-b)
        all_delta = 100*(fa-fb)
        contribution = (pair*weights).mean(0)
        total = contribution.sum(1)
        details = {}
        for j,c in enumerate(names):
            if n[j]:
                v = pair[:,:,j].mean(0)
                low,high,valid = ci(v,denom[:,j]>0)
                cl,ch,_ = ci(contribution[:,j],np.ones(len(v),dtype=bool))
                details[c] = dict(base_ap=100*b[:,0,j].mean(),ap=100*a[:,0,j].mean(),
                                  delta_pp=v[0],ci_low=low,ci_high=high,ci_n=valid,
                                  contribution_pp=contribution[0,j],contribution_low=cl,contribution_high=ch,
                                  s42=pair[0,0,j],s43=pair[1,0,j],s44=pair[2,0,j],
                                  tp50_ref=int(k[:,j,0].sum()),tp50=int(h[:,j,0].sum()),
                                  tp75_ref=int(k[:,j,1].sum()),tp75=int(h[:,j,1].sum()))
            else:
                details[c] = dict(contribution_pp=0.)
            entry = dict(dataset=ds,model=x,reference=y,category=c,slender_gt=int(n[j]),
                         all_gt=full_n[j],all_base_ap=100*fb[:,j].mean(),all_ap=100*fa[:,j].mean(),
                         all_delta_pp=all_delta[:,j].mean(),all_contribution_pp=all_delta[:,j].mean()/len(names))
            rows.append({**entry, **details[c]})
        assert abs(sum(r["contribution_pp"] for r in details.values())-total[0])<1e-8
        assert abs(sum(r["all_contribution_pp"] for r in rows[-len(names):])-all_delta.mean())<1e-8
        sel = np.array([c in FOCUS[ds] for c in names])
        other = denom[:,~sel].sum(1)
        remainder = np.sum(pair.mean(0)[:,~sel]*denom[:,~sel],1)/np.maximum(1,other)
        keep = np.ones(len(other),bool)
        if ds=="gc10":
            assert DOMINANT[ds] == names[sel.tolist().index(True)]
            assert other[0] == 23
        else:
            assert other[0] == 6
        rec = dict(dataset=ds,model=x,reference=y,all_pp=all_delta.mean(),slender_pp=total[0],
                   slender_ci=ci(total,keep),core_n=int(n[sel].sum()),core_sum_pp=contribution[0,sel].sum(),
                   rest_n=int(other[0]),rest_renorm_pp=remainder[0],rest_ci=ci(remainder,other>0),
                   core_tp50=[int(t[:,sel,0].sum()) for t in (k,h)],core_tp75=[int(t[:,sel,1].sum()) for t in (k,h)],
                   rest_tp50=[int(t[:,~sel,0].sum()) for t in (k,h)],rest_tp75=[int(t[:,~sel,1].sum()) for t in (k,h)])
        if x=="dspan" and y=="r0":
            principal = read_json(REPORT/"bootstrap_dspan_r0_direct_dfree_3seed.json")[ds]["paired"]["r0"]
            np.testing.assert_allclose(principal["slender"]["ci95_pp"],rec["slender_ci"][:2],atol=1e-8,rtol=0)
            assert abs(principal["all"]["delta_pp"]-rec["all_pp"])<1e-8
        if x=="kd":
            logged = read_json(REPORT/"repair_audit.json")["intervals"][ds][y]
            np.testing.assert_allclose(logged["slender"]["ci95_pp"],rec["slender_ci"][:2],atol=1e-8,rtol=0)
            assert abs(logged["all"]["delta_pp"]-rec["all_pp"]) < 1e-8
        if x=="edge":
            logged = read_json(REPORT/"projection_audit.json")["datasets"][ds]["intervals"][y]
            np.testing.assert_allclose(logged["slender"]["ci95_pp"],rec["slender_ci"][:2],atol=1e-8,rtol=0)
            assert abs(logged["all"]["delta_pp"]-rec["all_pp"]) < 1e-8
        totals.append(rec)
    return rows,totals


def md(rows,totals):
    out=["# 细长组的增减来自哪些类别", "",
         "同库同种子相减后平均。AP 差值与贡献均为百分点。模型均按全类别验证成绩选权。这里重放已有验证预测，不用分类结果选模型。", "",
         "[逐类原数与各训练种子](focus_classes.csv) · [汇总与预测指纹](focus_audit.json) · [计算程序](../scripts/focus_review.py) · [查看对应原图与预测框](逐框复核.html)","",
         "总体 mAP 给各类相同权重。细长组按原图 AR≥4 的各类真值数加权。某类贡献等于该类 AP 差乘以其权重，贡献之和还原细长组或总体差值。去掉一类后按剩余真值数重新归一。不同形状组采用各自的匹配，不能用它们反推全类 mAP。","",
         "按原配对抽样复算 5,000 次。单类 AP 的 95% 百分位区间只使用该类存在的抽样，最后一列给有效次数。缺类时该类对总分的贡献为零。区间只反映开发样本构成，未校正事后分类比较，稀有类不能由此推断稳定收益。","",
         "正确数按组内同类一对一匹配和置信度至少 0.25 分别统计。箭头为参照到模型，三个种子累计。同一批真值重复了三次。AP 使用从 0.001 起的完整排序，正确数与 AP 不必同向。",""]
    def arrow(t):
        return f"{t[0]} → {t[1]}"
    for ds in ("neu","gc10"):
        lab = "NEU-DET" if ds=="neu" else "GC10-DET"
        title = "划痕与夹杂" if ds=="neu" else "焊缝线"
        extra = "余下 6 框" if ds=="neu" else "去焊缝线后 23 框"
        out += [f"## {lab}", "", f"中间两列的重点类别为{title}，对应 {58 if ds=='neu' else 43} 个细长真值。{extra}的 AP 差值按剩余真值重新归一。", "",
                f"| 模型减参照 | 总体 | 细长 | {title}贡献 | 重点类 TP75 | {extra} Δ | 余下 TP75 |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for r in totals:
            if r["dataset"] != ds:
                continue
            out.append(f"| {MODELS[r['model']]} 减 {MODELS[r['reference']]} | {r['all_pp']:+.2f} | "
                       f"{r['slender_pp']:+.2f} | {r['core_sum_pp']:+.2f} | {arrow(r['core_tp75'])} | "
                       f"{r['rest_renorm_pp']:+.2f} | {arrow(r['rest_tp75'])} |")
        for r in totals:
            if r["dataset"] != ds or r["model"] not in ("dspan","kd","edge"):
                continue
            x,y = r["model"],r["reference"]
            if x=="dspan" and y!="r0":
                continue
            if x=="edge" and y not in ("r0","global"):
                continue
            out += ["",f"### {MODELS[x]} 相对 {MODELS[y]} 的细长组分解","",
                    "| 类别 | 真值 | Δ AP | 95% 区间 | 贡献 | TP50 | TP75 | 有效抽样 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|"]
            selected = [t for t in rows if (t["dataset"],t["model"],t["reference"])==(ds,x,y)]
            for t in sorted(selected,key=lambda e:-e["slender_gt"]):
                if not t["slender_gt"]:
                    continue
                out.append(f"| {t['category']} | {t['slender_gt']} | {t['delta_pp']:+.2f} | "
                           f"[{t['ci_low']:+.2f}, {t['ci_high']:+.2f}] | {t['contribution_pp']:+.3f} | "
                           f"{t['tp50_ref']} → {t['tp50']} | {t['tp75_ref']} → {t['tp75']} | {t['ci_n']} |")
            out += ["",f"{extra}的差为 {r['rest_renorm_pp']:+.2f} pp，95% 区间 "
                    f"[{r['rest_ci'][0]:+.2f}, {r['rest_ci'][1]:+.2f}]，有效 {r['rest_ci'][2]} 次。"
                    "没有细长标注的类别只进入总体分解，详见逐类表。"]
        out.append("")
    return "\n".join(out)


def run(mode):
    checks, rows, totals = {}, [], []
    repair = {} if mode=="preview" else read_json(REPORT/"repair_audit.json")["intervals"]
    transfer = {} if mode=="preview" or not (REPORT/"projection_audit.json").exists() else read_json(REPORT/"projection_audit.json")["datasets"]
    for ds in ("neu","gc10"):
        new, agg = batch(ds,ds in repair,checks,transfer.get(ds,{}).get("average",{}))
        rows += new
        totals += agg
        print(ds, len(new), "category rows", len(agg), "paired contrasts", flush=True)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    summary=dict(runs=checks,focus=FOCUS,script=digest(Path(__file__)),contrasts=totals)
    products={"focus_classes.csv":out.getvalue().encode("utf-8-sig"),
              "focus_audit.json":json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False).encode("utf-8"),
              "细长类别贡献.md":md(rows,totals).encode("utf-8")}
    dst = RUNS/"tmp/focus" if mode=="preview" else REPORT
    if mode=="preview":
        dst.mkdir(parents=True,exist_ok=True)
    for name,blob in products.items():
        if mode=="verify":
            assert (dst/name).read_bytes() == blob,name
        else:
            (dst/name).write_bytes(blob)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("preview","final","verify"))
    run(parser.parse_args().mode)
