"""Closed NEU snapshot through Flexure. All reported scores are percentages or points."""
from pathlib import Path
import io,csv,json,sys,hashlib,math
from statistics import mean, stdev
from itertools import combinations

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/"runs"
OUT=ROOT/"reports/sensitivity"
BASE="neu_r0"
SEEDS=(42,43,44)
FIVE=(42,43,44,45,46)
FIRST="""neu_dfree neu_dgrid neu_direct neu_dlinear neu_dshape neu_dside neu_dspan neu_fpn neu_fpnspan neu_fullfree neu_fullgrid neu_fullspan neu_p3dw neu_p3dwspan neu_r1m""".split()
GROUPS="""bd_neu_expand
bs_neu_pair
cm_neu_cross
cp_neu_direct
cp_neu_disputed
cp_neu_shared
da_neu_paired
df_neu_restore
eg_neu_guided
en_neu_bounded
ex_neu_anchor
fm_neu_signed
ft_neu_shared
fx_neu_bend
gp_neu_vacant
iv_neu_joint
kd_neu_dspan
kr_neu_sides
lf_neu_integral
neu_dfree
neu_dgrid
neu_direct
neu_dlinear
neu_dshape
neu_dside
neu_dspan
neu_fpn
neu_fpnspan
neu_fullfree
neu_fullgrid
neu_fullspan
neu_p3dw
neu_p3dwspan
neu_r1m
nm_neu_normal
od_neu_cross
ph_neu_paired
pt_neu_edge
px_neu_exchange
rk_neu_cross
rm_neu_normal
rm_neu_rim
rq_neu_restore
rs_neu_profile
sl_neu_lines
slb_neu_short
sp_neu_axes
tv_neu_along
tv_neu_intact
tv_neu_isotropic
tv_neu_joint
tv_neu_ordinary
tv_neu_plain
vc_neu_axis
xp_neu_excess
xr_neu_flat
xr_neu_length
xr_neu_native""".split()
TITLES={"da_neu_paired":"换轴短向监督","ph_neu_paired":"双视图","rq_neu_restore":"完整来源补样",
"cm_neu_cross":"同框互补方向","rm_neu_rim":"长边残差","rk_neu_cross":"短向更新","fx_neu_bend":"保框弯曲",
"xp_neu_excess":"超额代价","tv_neu_joint":"短轴投影","xr_neu_flat":"等权关闭","cp_neu_shared":"双编码",
"sp_neu_axes":"双轴距离","slb_neu_short":"父格下传","bd_neu_expand":"扩展边界教师","vc_neu_axis":"取景"}
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def js(p):return json.loads(p.read_bytes())
def store(path,raw,mode):
    if mode=="verify":assert path.read_bytes()==raw,path
    elif mode=="write":path.write_bytes(raw)
def csvout(rows):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader();w.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")
def scores(n,s,proof,last=False):
    name=f"{n}_s{s}"
    d=RUNS/name
    f=d/("last_validation" if last else "validation")
    role="last" if last else "best"
    meta=js(d/"record.json");spec=meta["spec"]
    t=js(f/"metrics.json");g=t["groups"]
    assert "neu" in n.split("_") and "gc10" not in n and spec["dataset"]=="neu" and spec["seed"]==s
    assert meta["status"]=="completed" and t["name"]==name and t["input_shapes"]==[[672,672]]
    assert t["max_native_ap_error"]<1e-7 and (g["slender"]["n"],g["all"]["n"],len(g["all"]["classes"]))==(64,331,6)
    assert t["sha256"]==meta[role+"_sha256"]==sha(d/"weights"/(role+".pt"))
    paths=[d/"record.json",f/"metrics.json",f/"predictions.json.gz"]
    proof[name+"/"+role]={p.relative_to(ROOT).as_posix():sha(p)for p in paths}
    proof[name+"/"+role]["weight"]=t["sha256"]
    slender=g["slender"];a=g["all"]
    x=100*slender["weighted_ap"];y=100*a["macro_ap"]
    assert abs(x-100*sum(i["n"]*(i["ap"]or 0)for i in slender["classes"].values())/64)<1e-9
    assert abs(y-100*mean(i["ap"]for i in a["classes"].values()))<1e-9
    return x,y
def diff(a):return a[2]-mean(a[:2])
def loo(x):return min(map(mean,combinations(x,2)))
def positive(x,y):return x>0 and y>=0
def main(mode):
    assert mode in ("preview","write","verify")
    assert len(FIRST)==15 and len(set(GROUPS))==len(GROUPS)==58 and set(FIRST)<set(GROUPS)
    proof={}
    best=[scores(BASE,s,proof)for s in FIVE]
    last=[scores(BASE,s,proof,True)for s in FIVE]
    old=best[:3];x0,y0=zip(*old);u,v=map(mean,zip(*old));a,b=map(mean,zip(*best))
    base_sd=stdev(list(zip(*best))[0])
    rows=[]
    for n in GROUPS:
        vals=[scores(n,s,proof)for s in SEEDS]
        x,y=zip(*vals)
        paired=[x[i]-x0[i] for i in range(3)]
        overall=[y[i]-y0[i] for i in range(3)]
        px,py=mean(paired),mean(overall)
        mx,my=mean(x)-u,mean(y)-v
        nx,ny=mean(x)-a,mean(y)-b
        same=loo([i-u for i in x])
        assert abs(px-mx)<1e-11 and abs(py-my)<1e-11
        rows.append(dict(method=n,first15=n in FIRST,slender42=x[0],slender43=x[1],slender44=x[2],
            macro42=y[0],macro43=y[1],macro44=y[2],s44_vs_early=diff(x),slender_avg=mean(x),macro_avg=mean(y),
            slender_pair=px,slender_r0_3=mx,macro_pair=py,macro_r0_3=my,selection_pair=positive(px,py),
            selection_fixed3=positive(mx,my),point_flip=(px>0)!=(mx>0)or(py>=0)!=(my>=0),
            paired_loo_min=loo(paired),fixed3_loo_min=same,loo_positive_flip=(loo(paired)>0)!=(same>0),
            individual_sign_flips=sum((x[i]>u)!=(x[i]>x0[i]) for i in range(3)),
            slender_r0_5=nx,macro_r0_5=ny,descriptive_5=positive(nx,ny),one_sd_5=nx>=base_sd))
    effect=mean(r["s44_vs_early"] for r in rows if r["first15"])
    nflip=sum(r["point_flip"] for r in rows);nl=sum(r["loo_positive_flip"] for r in rows)
    assert nflip==0 and abs(effect-.39955)<.00001 and abs(diff(x0)-2.06268)<.00001
    changed=[r["method"] for r in rows if r["selection_fixed3"]!=r["descriptive_5"]]
    assert len(proof)==3*len(rows)+10
    lines=["# NEU 参照值敏感性复核","","[五种子基线](../protocol/五种子实测.md) · [明细 CSV](r0_mean_reference.csv) · [复核代码](../../scripts/sensitivity/r0_mean.py)","",
       "## 结论","",
       f"冻结到保框弯曲（Flexure）收尾。逐一核对 {len(rows)} 组 NEU 三种子配置，含消融、同轨迹读出和解析拟合，不能把这些组当作相互独立的训练。首批 15 组单独标记。每组只算一次，排除 GC10 和原版本身。重算 64 个原图 AR≥4 真值的类内数量加权 AP50–95、331 个真值的六类宏平均 mAP50–95，与保存的两项指标分别核对。","",
       f"**原三种子均值符号翻转 {nflip}/{len(rows)}。** R0 细长均值 {u:.6f}%，六类 {v:.6f}%。每个配置的三次差值均值与两个三种子均值之差恒等。最大浮点差 {max(max(abs(r['slender_pair']-r['slender_r0_3']),abs(r['macro_pair']-r['macro_r0_3'])) for r in rows):.2e} 点。保持原决定和旧区间原文，不用新的参照值重判。","",
       "令候选、原版各自的三次成绩为 Cᵢ、Bᵢ。由于各自等权，mean(Cᵢ−Bᵢ) = mean(Cᵢ)−mean(Bᵢ)。若只把点参照换成固定均值，仍同步重采样相同验证来源，来源区间也相同。加入训练随机性，或加入另外两个基线种子，属于不同的分析。","",
       f"**单次诊断会变。** 原来逐次对 R0 与逐次对固定 R0 三次均值相比，有 {sum(r['individual_sign_flips'] for r in rows)}/{3*len(rows)} 个细长单次正负判断变化。删一时固定 R0 三次均值，仅从候选中删，最低两次均差是否为正改变了 {nl} 组。删一结果只作诊断，历史门槛一律不追溯重算。","",
       "## s44 偏高的参照范围","",
       f"R0 s44 细长为 {x0[2]:.5f}%，较 s42、s43 均值 {mean(x0[:2]):.5f}% 高 {diff(x0):.5f} 点，全类为原三次最低（{y0[2]:.5f}%）。首批 15 个非 R0 的 neu_ 配置按各自 s44 减其自身前两次均值，等权为 {effect:+.5f} 点。该差值不能解释成相对 R0 的改进。扩展到表中全部 {len(rows)} 个配置时，相同统计量为 {mean(r['s44_vs_early'] for r in rows):+.5f} 点。","",
       "## 另外两次原版改变了参照水平","",
       f"五次原版均值换成细长 {a:.6f}%、六类 {b:.6f}%，比原三次参照增加了 {a-u:.6f}、{b-v:.6f} 点。以下仅列算术影响，不对历史结果应用新规则。细长均值差的正向判断改变 {sum((r['slender_r0_3']>0)!=(r['slender_r0_5']>0) for r in rows)} 项，六类不降改变 {sum((r['macro_r0_3']>=0)!=(r['macro_r0_5']>=0) for r in rows)} 项。两项同时满足的状态有 {len(changed)} 处变化，涉及 "+ "、".join(changed)+"。","",
       "## 所有三种子配置","",
       "数值为百分点。配对与固定三次两列各按细长 / 六类展示。删一显示逐次配对下的最低两次细长均差与固定三次参照下的对应值。末列为更换成五次参照后的描述性差值。星号标记首批 15 项。","",
       "|配置|原配对|固定三次|均值翻转|删一原 / 固定|固定五次|","|---|---:|---:|---|---:|---:|"]
    for r in sorted(rows,key=lambda r:(r["method"]not in TITLES,not r["first15"],r["method"])):
        m=r["method"]
        label=TITLES.get(m,"")+f" `{m}`"+(" ★" if r["first15"] else "")
        lines.append(f"|{label}|{r['slender_pair']:+.3f} / {r['macro_pair']:+.3f}|{r['slender_r0_3']:+.3f} / {r['macro_r0_3']:+.3f}|否|{r['paired_loo_min']:+.3f} / {r['fixed3_loo_min']:+.3f}|{r['slender_r0_5']:+.3f} / {r['macro_r0_5']:+.3f}|")
    for f,data in {"r0_mean_reference.md":("\n".join(lines)+"\n").encode(),"r0_mean_reference.csv":csvout(rows),
                 "inputs.json":(json.dumps(dict(inputs=proof,code=sha(Path(__file__))),indent=2,sort_keys=True)+"\n").encode()}.items():
        store(OUT/f,data,mode)
    print(mode,len(rows),len(proof),nflip,nl,effect,changed)
if __name__=="__main__":
    main(*sys.argv[1:])
