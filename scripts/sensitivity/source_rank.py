"""How dependent are fixed R0 point ranks on validation sources? No selection or re-training."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"reports/protocol"
seeds=[42,43,44,45,46]
roles={"best":"最佳","last":"末轮"}
sha=lambda p:sha256(p.read_bytes()).hexdigest()

def table(role,metric,i):
    meta=json.loads((BASE/"r0_stats.json").read_bytes())
    p=ROOT/"runs"/"protocol"/f"neu_r0_{role}.npy"
    assert meta["seeds"]==seeds and sha(p)==meta["summary"][role]["cache"]
    data=np.load(p,allow_pickle=False)[:,:,i]
    assert data.shape==(5,5001)
    expected=[x[metric] for x in sorted(meta["records"],key=lambda d:d["seed"])if x["role"]==role]
    np.testing.assert_allclose(data[:,0],expected,atol=1.e-9,rtol=0.)
    valid=np.isfinite(data[:,1:]).all(0)
    samp=data[:,1:][:,valid]
    assert valid.sum()>4950
    # Average rank for exact ties. Rank fractions on ties are split symmetrically.
    first=(samp==samp.max(0))
    first=first/first.sum(0)
    assert np.isclose(first.mean(1).sum(),1.)
    out=[]
    for k,s in enumerate(seeds):
        other=np.delete(data,k,0)
        diff=data[k]-other.mean(0)
        np.testing.assert_allclose(diff,(5*data[k]-data.sum(0))/4,rtol=1.e-11,atol=1.e-11)
        lo,hi=np.quantile(diff[1:][valid],[.025,.975],method="linear")
        rank=1+np.sum(data[:,0]>data[k,0])
        out.append(dict(seed=s,observed=float(data[k,0]),rank=int(rank),difference=float(diff[0]),
                        source95=[float(lo),float(hi)],first_pct=100*float(first[k].mean()),valid=int(valid.sum())))
    assert abs(sum(d["difference"]for d in out))<1e-10
    return out

def run(action):
    assert action in ("preview","write","verify")
    record=dict(baseline=sha(BASE/"r0_stats.json"),script=sha(Path(__file__)),rows={})
    text=["# 原版 s44 在验证来源变化后是否仍然领先","","[五个原版种子](五种子实测.md) · [各类别贡献](README.md) · [代码](../../scripts/sensitivity/source_rank.py) · [未舍入数据](source_rank.json)","",
          "固定原版五个种子及其各自的权重，使用原来保存的同一批 5,000 次来源重采样。每次抽 144 个验证来源，有放回，五份模型共享本次抽取。以下比较每个种子和其余四个种子的均值。差值与区间单位为百分点。第一名占比按并列份数平分。",""]
    for role in roles:
        record["rows"][role]={}
        for i,(metric,title) in enumerate([("slender","细长 AP50–95"),("all","六类 mAP50–95")]):
            vals=table(role,metric,i)
            record["rows"][role][metric]=vals
            text += [f"## {roles[role]}权重的{title}","","|种子|完整验证得分 %|原排名|相对其余四次|来源 95% 区间|第一名占比|","|---|---:|---:|---:|---:|---:|"]
            for r in vals:
                lo,hi=r["source95"]
                text.append(f'|{r["seed"]}|{r["observed"]:.3f}|{r["rank"]}|{r["difference"]:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{r["first_pct"]:.2f}%|')
            text.append("")
    x,y=(record["rows"][role]["slender"][2] for role in roles)
    print("s44",x,y,flush=True)
    text += ["## 解读","",f'在完整验证来源下，s44 的最佳权重细长成绩排第 {x["rank"]}，末轮排第 {y["rank"]}。固定这五份最佳权重，只改变验证来源构成，s44 排在第一的占比为 {x["first_pct"]:.2f}%。'+
              ("它与其他四次均值的差异区间覆盖零，不能把相对领先视为与验证来源无关的现象。" if x["source95"][0]<=0<=x["source95"][1] else "来源区间未覆盖零，仍须另行考虑训练随机性。"),"",
              "这是在看到 s44 得分后做的条件诊断。没有增加新种子，重采样次数不等于独立训练次数。这里固定五份权重，所以只看来源变化，不评估离群概率，不作删种子或模型晋级依据。后续候选仍按[新预设](R0五种子比较预设.md)做来源和种子的联合重采样。"]
    files={"source_rank.json":json.dumps(record,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",
           "原版排名敏感性.md":"\n".join(text)+"\n"}
    if action=="preview":return
    for name,data in files.items():
        p=BASE/name
        if action=="write" and not p.exists():
            with p.open("xb") as f:f.write(data.encode())
        else:assert p.read_bytes()==data.encode()
if __name__=="__main__":run(sys.argv[1])
