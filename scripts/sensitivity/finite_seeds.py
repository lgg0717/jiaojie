"""Enumerate two independent draws of three and five scores from the same empirical R0 population."""
from pathlib import Path
from itertools import combinations_with_replacement,product
from decimal import Decimal as Q,localcontext
from hashlib import sha256
from collections import Counter
from math import factorial,prod
import csv,sys,json

D=Path(__file__).resolve().parents[2]/"reports"/"protocol"
def outcomes(q,k):
    f=Counter()
    for x in combinations_with_replacement(q,k):
        f[sum(x)/k]+=factorial(k)//prod(factorial(n)for n in Counter(x).values())
    assert sum(f.values())==len(q)**k
    return f

def compute(q):
    assert len(set(q))==len(q)==5
    mean=sum(q)/5;sig=(sum((v-mean)**2 for v in q)/4).sqrt()
    c=outcomes(q,3);b=outcomes(q,5)
    a=Counter()
    for v,p in c.items():
        for u,r in b.items():a[v-u]+=p*r
    n=sum(a.values())
    assert n==5**8
    assert abs(sum(e*w for e,w in a.items())/n)<Q('1e-30')
    var=sum(e*e*w for e,w in a.items())/n
    assert abs(var-sig*sig*4/5*(1/Q(3)+1/Q(5)))<Q('1e-30')
    counts=[sum(z for k,z in a.items() if k>=x)for x in (1,sig)]
    # A distinct computation visits all ordered 5^8 draws in binary floating point.
    u=[sum(v)/3 for v in product(map(float,q),repeat=3)]
    v=[sum(x)/5 for x in product(map(float,q),repeat=5)]
    for threshold,ct in zip((1.,float(sig)),counts,strict=True):
        assert sum(x-y>=threshold for x in u for y in v)==ct
    return dict(n=n,at_least_one=counts[0],at_least_sd=counts[1],sd=float(sig),difference_sd=float(var.sqrt()))

def main(mode):
    assert mode in ("write","verify")
    path=D/"r0_readouts.csv"
    r=list(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert [int(y["seed"])for y in r]==[42,43,44,45,46]
    z=json.loads((D/"r0_stats.json").read_bytes())["summary"]
    d={}
    doc=["# 同一原版也可能出现一分的差距","",
         "[五次实测](五种子实测.md) · [正式判定](R0五种子比较预设.md) · [独立穷举程序](../../scripts/sensitivity/finite_seeds.py) · [次数](finite_seeds.json)","",
         "这是一项解释波动的补充算术检查。只固定现有 NEU 验证图和 R0 的五个细长分数，假设两个组都从这五个分数中独立、等概率、有放回抽取。第一组抽 3 个，第二组抽 5 个。先算各组均值，再算第一组减第二组。两个组均无候选模型。","",
         "共有 5⁸ = 390,625 种有序抽取。虽然两个组用的是同一批原版分数，均值差仍可能达到一个百分点。下表只计正方向。末轮行的一个标准差取自五份末轮，仅帮助理解波动，正式门槛仍用最佳权重。","",
         "|原版权重|样本标准差（点）|差值至少 +1 点|差值至少 +1 个该行标准差|",
         "|---|---:|---:|---:|"]
    with localcontext()as ctx:
        ctx.prec=50
        for key,label in (("best","最佳"),("last","末轮")):
            q=[Q(t[key+"_slender"]) for t in r]
            assert max(abs(float(x)-y)for x,y in zip(q,z[key]["slender"]["scores"],strict=True))<1.e-10
            h=d[key]=compute(q)
            assert abs(h["sd"]-z[key]["slender"]["sd"])<1.e-10
            doc.append(f"|{label}|{h['sd']:.6f}|{h['at_least_one']:,} 次（{100*h['at_least_one']/h['n']:.3f}%）|{h['at_least_sd']:,} 次（{100*h['at_least_sd']/h['n']:.3f}%）|")
    doc+=["",
          "这些占比仅描述五个固定数值构成的经验分布。抽样可能重复同一编号，不能把 390,625 次组合当成额外训练次数或独立证据。也不能把频率当成真实误报率、候选的 p 值或新种子会达到的概率。",
          "",
          "实际决策始终以已定的五次 R0 均值作点参照，再用共同来源与独立种子 5,000 次联合重采样给出差异区间。实用幅度与改善方向分别报告。只有五次训练，分布尾部和同一验证集反复开发引入的偏差仍未知。"]
    d["scores_sha256"]=sha256(path.read_bytes()).hexdigest()
    d["script_sha256"]=sha256(Path(__file__).read_bytes()).hexdigest()
    for file,b in (("finite_seeds.json",json.dumps(d,sort_keys=True,indent=2)+"\n"),("一分的含义.md","\n".join(doc)+"\n")):
        p=D/file
        if mode=="verify"or p.exists():assert p.read_bytes()==b.encode()
        else:
            with p.open("xb")as f:f.write(b.encode())
    print(mode,d["best"],d["last"])
if __name__=="__main__":main(*sys.argv[1:])
