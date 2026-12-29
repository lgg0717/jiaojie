"""Build the development comparison and check aggregate scores from class tables."""
from .base import B, C, OUT, DATASETS, METHODS, LOCK, check, Path
from statistics import mean
import math
import io

LABEL = dict(R0="YOLO11n", S="S", D3="D3", v8="YOLOv8n", v26="YOLO26n",
             light="LightSDD", v26_e2e="YOLO26n-E2E")
DOM = dict(neu="scratches", gc10="welding_line")
COUNTS = dict(neu=(331,64,30), gc10=(349,66,23))
ENDPOINTS = ("slender","all","slender_without_dominant","other","all_without_dominant")


def verify_classes(ds, role, means, rows):
    results = []
    for group in ("all","slender","other"):
        data = {}
        for name in C.NAMES[ds]:
            block = [x for x in rows if x["group"] == group and x["category"] == name]
            sizes = {int(x["gt"]) for x in block}
            assert len(sizes) == 1
            n = sizes.pop()
            line = dict(ds=ds, role=role, group=group, category=name, gt=n)
            for arm, tag in LABEL.items():
                part = [x for x in block if x["arm"] == arm]
                assert len(part) == int(means[arm]["n"])
                assert all(bool(r["ap"]) == (n > 0) for r in part)
                line[tag] = mean(float(r["ap"]) for r in part) if n else ""
            results.append(line)
            if n:
                data[name] = line
        total, slim, remaining = COUNTS[ds]
        assert sum(r["gt"] for r in data.values()) == {"all":total,"slender":slim,"other":total-slim}[group]
        if group == "slender":
            assert data[DOM[ds]]["gt"] == slim - remaining
        for arm, tag in LABEL.items():
            if group == "all":
                score = mean(r[tag] for r in data.values())
            else:
                score = sum(r[tag]*r["gt"] for r in data.values())/sum(r["gt"] for r in data.values())
            assert abs(score-float(means[arm][group])) < 1e-9
            if group == "slender":
                rem = sum(r[tag]*r["gt"] for cat,r in data.items() if cat != DOM[ds])/remaining
                assert abs(rem-float(means[arm]["slender_without_dominant"])) < 1e-9
                if arm != "D3":
                    delta = float(means["D3"]["slender"]) - score
                    common = data[DOM[ds]]
                    portion = (common["D3"] - common[tag])*common["gt"]/slim
                    rest = (float(means["D3"]["slender_without_dominant"])-rem)*remaining/slim
                    assert abs(delta-portion-rest) < 1e-9
                    print(ds,role,tag,"dominant+rest",round(portion,4),round(rest,4))
    return results


def plot(cells):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    import numpy as np
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(12.4,5.5),dpi=175,facecolor="white")
    dark, muted = "#172C42", "#486277"
    ink = ["#116C6A","#AC4B13"]
    fig.text(.034,.91,"D3 与三种外部检测器的精度差",fontsize=18,color=dark,weight="bold")
    fig.text(.035,.84,"差值为 D3 减去外部方法，单位为百分点。圆点表示均值差，横线表示逐项 95% 区间。",fontsize=11,color=muted)
    ypos = [6,5,4,2.5,1.5,.5]
    keys = [(d,a) for d in DATASETS for a in METHODS]
    for j,(k,title) in enumerate([("slender","细长 AP50–95"),("all","全类 mAP50–95")]):
        x0 = .22 + .402*j
        ax = fig.add_axes([x0,.195,.292,.514])
        bars = [cells[d,"best",a,k] for d,a in keys]
        step = 5 if not j else 2
        lo = step*math.floor(min(float(x["low"]) for x in bars)/step)
        hi = step*math.ceil(max(float(x["high"]) for x in bars)/step)
        ax.set_xlim(lo-.15*step,hi+.15*step)
        ax.set_ylim(-.1,6.6)
        ax.set_xticks(np.arange(lo,hi+step/2,step))
        ax.set_yticks([])
        ax.tick_params(axis="x",length=0,labelsize=10,colors=muted,pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",color="#DCE5E9",lw=.8,zorder=0)
        ax.axvline(0,color=muted,lw=1.25,zorder=2)
        ax.axhline(3.25,color="#DCE5E9",lw=.9)
        ax.set_title(title,loc="left",color=dark,fontsize=13,pad=10,weight="bold")
        for i,(y,r) in enumerate(zip(ypos,bars)):
            val,left,right = (float(r[p]) for p in ("diff","low","high"))
            color = ink[i//3]
            ax.plot([left,right],[y,y],lw=2.2,color=color,solid_capstyle="round",zorder=3)
            ax.scatter([val],[y],s=66,facecolors=color,edgecolors="white",zorder=4)
            ax.text(1.035,y,f"{val:+.2f}",transform=ax.get_yaxis_transform(),
                    va="center",color=color,fontsize=11,weight="bold")
            if not j:
                ax.text(-.055,y,LABEL[keys[i][1]],transform=ax.get_yaxis_transform(),
                        ha="right",va="center",fontsize=11,color=dark)
                if i in (1,4):
                    ax.text(-.638,y,keys[i][0].upper(),transform=ax.get_yaxis_transform(),
                            color=color,weight="bold",fontsize=12,va="center")
    fig.text(.035,.038,"开发验证集  /  每种方法 3 个训练种子  /  按全类 mAP 选轮  /  来源与训练种子联合重采样 5,000 次  /  两图横轴范围不同",fontsize=10,color=muted)
    stream = io.BytesIO()
    fig.savefig(stream,format="png")
    plt.close(fig)
    return stream.getvalue()

def build():
    check()
    dest = OUT/"overview.json"
    if dest.exists():
        C.check(C.load(dest)["files"])
        print("PASS | verified derived tables and figure")
        return
    refs = [LOCK, Path(__file__),OUT/"timing.csv"]
    table, classes, cells = [], [], {}
    speed = {(x["ds"],x["arm"]):x for x in B.read_csv(OUT/"timing.csv")}
    for ds in DATASETS:
        for role in ("best","last"):
            folder = OUT/ds/role
            record = folder/"verified.json"
            C.check(C.load(record)["files"])
            refs.append(record)
            means = {r["arm"]:r for r in B.read_csv(folder/"means.csv")}
            classes.extend(verify_classes(ds,role,means,B.read_csv(folder/"by_class.csv")))
            for c in B.read_csv(folder/"contrasts.csv"):
                cells[ds,role,c["right"],c["metric"]] = c
            for arm,tag in LABEL.items():
                row = dict(method=tag, **means[arm])
                for k in ENDPOINTS:
                    c = cells.get((ds,role,arm,k),{})
                    for f in ("diff","low","high"):
                        row["D3_minus_method_"+k+"_"+f] = c.get(f,"")
                for k in ("params","gflops","p50_ms","p95_ms","square_slender","square_all"):
                    row[k] = speed.get((ds,arm),{}).get(k,"") if role == "best" else ""
                table.append(row)
    assert len(cells) == 120 and len(table) == 28 and len(classes) == 96
    for name,rows in (("overview.csv",table),("class_means.csv",classes)):
        p = OUT/name
        B.save_csv(p,rows)
        refs.append(p)
    figure = OUT/"comparison.png"
    content = plot(cells)
    if not figure.exists():
        with figure.open("xb") as file:
            file.write(content)
    assert figure.read_bytes() == content
    C.save(dest,dict(files=C.hashes([*refs,figure]),rows=len(table),class_rows=len(classes)))
    print("PASS | recomputed group averages and dominant-class contributions from class AP")


if __name__ == "__main__":
    build()
