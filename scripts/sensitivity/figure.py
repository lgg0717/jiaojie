"""Plot the audited NEU seed readouts and the original 15-configuration diagnostic."""
import csv,sys,io,json
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scripts.sensitivity.r0_mean import ROOT,OUT,sha,js,FIRST

BASE=ROOT/"reports/protocol"
DARK="#142F42"; BLUE="#006D79"; GRAY="#647487"; ORANGE="#A94817"; GRID="#DFE6EB"
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def plot():
    r=js(BASE/"r0_stats.json")["summary"]
    s=read(BASE/"r0_readouts.csv")
    z=read(OUT/"r0_mean_reference.csv")
    assert [int(m["seed"]) for m in s]==list(range(42,47))
    hist={x["method"]:float(x["s44_vs_early"]) for x in z if x["first15"]=="True"}
    assert set(hist)==set(FIRST)
    offset=mean(hist.values())
    base=r["best"]["slender"]["scores"]
    jump=base[2]-mean(base[:2])
    mpl.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,"pdf.fonttype":42,
        "axes.unicode_minus":False,"text.color":DARK,"axes.labelcolor":DARK,"xtick.color":GRAY,"ytick.color":DARK})
    fig=plt.figure(figsize=(12.4,7.7),facecolor="white")
    fig.text(.052,.948,"NEU    /    YOLO11n     +     R0",size=10,color=BLUE,weight="bold")
    fig.text(.95,.948,"验证集  ·  144 张图像  /  64 个细长标注",size=10,color=GRAY,ha="right")
    fig.text(.052,.882,"s44 的细长得分较高，新增的 s45 更高",size=21,weight="bold")
    fig.text(.052,.833,"最佳权重按全类成绩选取。末轮固定为第 100 轮，所有数值来自独立复评。",size=11,color=GRAY)
    def decorate(ax):
        ax.set_axisbelow(True);ax.grid(axis="x",lw=.65,color=GRID)
        ax.spines[:].set_visible(False);ax.tick_params(axis="both",length=0,pad=6)
    for number,(k,title,y) in enumerate([("slender","A   细长 AP50–95（%）",.481),("all","B   六类 mAP50–95（%）",.141)]):
        ax=fig.add_axes([.09,y,.405,.217]);decorate(ax)
        fig.text(.053,y+.248,title,size=12,weight="bold")
        best=np.array([float(t["best_"+k])for t in s])
        last=np.array([float(t["last_"+k])for t in s])
        for role,vals in (("best",best),("last",last)):
            np.testing.assert_allclose(vals,r[role][k]["scores"],atol=1e-9,rtol=0)
        ax.set(xlim=(46.3,54.7),ylim=(4.65,-.65),yticks=range(5),yticklabels=[f"s{j}"for j in range(42,47)],xticks=np.arange(47,55,1))
        for i,(a,b)in enumerate(zip(best,last)):
            ax.plot([a,b],[i,i],color="#AFBECA",lw=1.6,zorder=2)
            for x,col,mark,direction in [(a,BLUE,"o",1 if a>b else -1),(b,GRAY,"s",-1 if a>b else 1)]:
                ax.scatter([x],[i],s=46,marker=mark,c=col,zorder=3)
                ax.annotate(f"{x:.2f}",(x,i),xytext=(direction*7,0),textcoords="offset points",ha="left"if direction>0 else "right",va="center",size=9.6,color=col)
        ax.tick_params(axis="x",labelsize=8.7)
    fig.legend(handles=[Line2D([],[],color=col,marker=m,linestyle="",label=lab,markersize=6) for col,m,lab in
        [(BLUE,"o","最佳"),(GRAY,"s","末轮")]],loc="center left",bbox_to_anchor=(.33,.735),ncol=2,frameon=False,handletextpad=.24,columnspacing=.9,fontsize=9.5)
    ax=fig.add_axes([.655,.141,.302,.557]);decorate(ax)
    fig.text(.554,.729,"C   s44 相对自身 s42、s43 均值的细长差（点）",size=11.7,weight="bold")
    vals=[("R0",jump),("其他 15 项均值",offset)]+[(k.removeprefix("neu_"),v) for k,v in sorted(hist.items(),key=lambda pair:-pair[1])]
    ax.set(xlim=(-2.55,3.25),ylim=(16.8,-.85),xticks=[-2,-1,0,1,2,3],yticks=list(range(17)),yticklabels=[e[0] for e in vals])
    ax.tick_params(axis="both",labelsize=9.3)
    ax.axvline(0,lw=1,color=GRAY)
    ax.axhline(1.62,lw=.8,color=GRID)
    for i,(name,v) in enumerate(vals):
        col=[ORANGE,BLUE][i]if i<2 else GRAY
        ax.plot([0,v],[i,i],lw=2 if i<2 else 1.1,color=col)
        ax.scatter([v],[i],s=43 if i<2 else 16,c=col,zorder=4,marker="D"if i==1 else "o")
        ax.annotate(f"{v:+.2f}",(v,i),xytext=(6 if v>=0 else -6,0),textcoords="offset points",ha="left" if v>=0 else "right",va="center",color=col,size=9,weight="bold"if i<2 else "normal")
        ax.get_yticklabels()[i].set_color(col)
    fig.text(.052,.048,f"五次最佳细长均值 {np.mean(base):.3f}%，样本标准差 {np.std(base,ddof=1):.3f} 点。右图仅含首批 15 个配置和原版，各配置以自身前两次为参照。",color=GRAY,size=9.8)
    return fig
def run(mode):
    assert mode in ("preview","write","verify")
    fig=plot()
    for ext in ("png","pdf"):
        buf=io.BytesIO()
        fig.savefig(buf,format=ext,dpi=220,metadata=({"Creator":"NEU seed audit","CreationDate":None,"ModDate":None}if ext=="pdf"else {"Software":"NEU seed audit"}))
        dest=(ROOT/"runs/tmp" if mode=="preview" else BASE)/("seed_readout."+ext)
        if mode=="verify" or (mode=="write" and dest.exists()):assert dest.read_bytes()==buf.getvalue(),dest
        else:dest.write_bytes(buf.getvalue())
        print(dest.name,sha(dest))
    plt.close(fig)
if __name__=="__main__":run(*sys.argv[1:])
