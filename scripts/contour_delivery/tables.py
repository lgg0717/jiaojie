"""Regenerate tidy paper tables and scale-independent SVG figures from reviewed evidence."""
from scripts.contour_delivery.dashboard import (
    ROOT, REPORTS, DEST, DATA, ROLES, METRICS, ARMS, formal, extra, sha, note, FINGERPRINTS, load, same
)
from pathlib import Path
from html import escape
import sys
import io
import csv
import json
import math
import hashlib

OUT=DEST/"tables"
DS={"neu":"NEU-DET","gc10":"GC10-DET"}
TAGS={"off":"关闭标定","transposed":"交换方向","blind":"清空像素","move":"只改位置","quality":"只改分值",
      "short":"短向位移","long":"长向位移","candidate":"纯候选","clip":"只裁边","vote":"投票",
      "constant":"无剖面网络","anonymous":"再去类别","interior":"再去画幅","span70":"画幅补齐",
      "template":"模板补齐","r0_main":"全宽加标定","r0":"原版"}
LABEL={"all":"全类","slender":"细长"}
VERIFY=False
OUTPUTS={}


def save(name,data):
    f=OUT/name
    assert f.resolve()==f and f.parent==OUT
    if not f.exists() and not VERIFY:
        with f.open("xb") as stream: stream.write(data)
    assert f.read_bytes()==data,f
    OUTPUTS[name]=sha(f)


def table(name,headers,items):
    s=io.StringIO(newline="")
    w=csv.writer(s,lineterminator="\r\n")
    w.writerow(headers)
    for row in items:
        assert len(row)==len(headers),(row,headers)
        for v in row:
            assert v is None or type(v) in (str,int,float,bool) and (type(v)!=float or math.isfinite(v))
        w.writerow([format(x,".10f") if type(x)==float else x for x in row])
    assert len(list(csv.reader(io.StringIO(s.getvalue()))))==len(items)+1>1
    save(name+".csv",s.getvalue().encode("utf-8-sig"))


def tables(data):
    core=[];detail=[];classes=[];tiers=[];points=[];factor=[];fcompare=[];ctrl=[];latency=[];nest=[];ap=[];counts=[]
    for ds,x in data.items():
        base=DATA[ds]
        files=load(base+"/main/decision")
        controls=load("contour_factor/"+ds+"/summary")
        for role in ROLES:
            r=x["roles"][role]
            z=load(base+"/main/secondary")[role]
            versions=sorted([v for v in files["records"] if v["role"]==role],key=lambda a:a["seed"])
            assert len(versions)==3
            for i,a in enumerate(versions):
                for key in METRICS: same(a[key],r["metrics"][key]["scores"][i])
                detail.append([ds,role,a["seed"],a["epoch"],a["slender"],a["all"],a["detector"],a["deployment"]])
            for key in METRICS:
                p=r["metrics"][key]
                core.append([ds,role,key,p["n"],p["ref"],p["dispersion"],p["measured"],p["sd"],*p["diff"],
                             *p["deletion"],p["nDrop"],*p["noMain"],*p["drop"]])
                for k,n,b,c,w in p["classes"]:
                    classes.append([ds,role,key,k,n,b,c,c-b if n else None,w])
                for arm,d in p["tests"].items(): ctrl.append([ds,role,key,arm,p["measured"]-d[0],p["measured"],*d])
                for j in range(10):
                    ap.append([ds,role,key,50+j*5,*[p["traces"][k][j] for k in ("base","off","move","quality","main")]])
                for name,(v,w,d) in p["factor"].items():
                    cost=controls["costs"][name+"_main"]
                    factor.append([ds,role,key,name,v,w,*d,*cost])
                for arm,items in controls["comparisons"].items():
                    c=items[role][key]
                    fcompare.append([ds,role,key,arm,c["value"],*c["joint95"]])
                for j,q in p["operating"].items():
                    for arm,values in q.items():
                        points.append([ds,role,key,int(j),arm,r["threshold"] if arm.endswith("_estimated") else .25,*values])
            for g,s in z["baseline"].items():
                for metric in ("weighted_ap","macro_ap","macro9_without_pit","macro9_without_weld","weighted_ap50",
                               "weighted_ap75","without_dominant"):
                    if s.get(metric) is not None:
                        b=s[metric];c=z["candidate"][g][metric]
                        tiers.append([ds,role,g,metric,s["n"],b,c,c-b])
        for platform,summary in x["latency"].items():
            for method,row in summary.items():
                latency.append([ds,platform,method,144,3,*row])
        for k,(b,c,d) in x["nested"].items():nest.append([ds,k,b,c,*d])
        for role in (*ROLES,"nested"):
            a=load(f"contour_compare/extent/{ds}_{role}")
            for g,t in a["results"].items():
                for comparator in ("main_minus_base","main_minus_off"):
                    z=t["comparisons"].get(comparator)
                    bounds=(z["interval"] if z else None) or [None,None]
                    counts.append([ds,role,g,t["boxes"],t["positive_sources"],comparator,
                                  *([z["reference"],z["main"],z["delta"]] if z else [None]*3),*bounds,z["draws"] if z else 0])
    context=["dataset","checkpoint","endpoint"]
    gap=["delta_pp","joint_low","joint_high"]
    table("01_primary",context+["gt","ref_mean","ref_sd","main_mean","main_sd"]+gap+
          ["loo_min","loo_max","other_gt","other_ref","other_main","other_delta","other_low","other_high"],core)
    table("02_students",["dataset","checkpoint","seed","epoch","slender_ap","macro_ap","detector_sha256","readout_sha256"],detail)
    table("03_classes",context+["class","gt","ref","main","delta_pp","contribution_pp"],classes)
    table("04_strata",["dataset","checkpoint","group","metric","group_gt_before_exclusion","ref","main","delta_pp"],tiers)
    table("05_iou",context+["iou_pct","ref","off","move","quality","main"],ap)
    table("06_controls",context+["arm","arm_score","main"]+gap,ctrl)
    table("07_factor",context+["detector","off","on"]+gap+["on_parameter_equivalent","on_estimated_ops"],factor)
    table("08_factor_deltas",context+["contrast"]+gap,fcompare)
    table("09_operating",context+["iou_pct","arm","cutoff","precision_pct","recall_pct","fp_per_image","other_recall_pct"],points)
    table("10_nested",["dataset","endpoint","teacher","main","delta_pp","source_low","source_high"],nest)
    table("11_field",["dataset","checkpoint","group","gt","positive_sources","contrast","reference","main","delta_pp",
                      "interval_low","interval_high","valid_draws"],counts)
    table("12_latency",["dataset","backend","implementation","images_per_seed","seeds","median_of_medians_ms","median_of_p95_ms"],latency)
    assert len(core)==8 and len(detail)==12 and len(classes)==64 and len(ctrl)==128 and len(fcompare)==96 and len(points)==96


INK="#172f41";GRAY="#587180";GREEN="#056e5a";BLUE="#345d9c";ORANGE="#a34620";LIGHT="#dce5e6"


class Figure:
    def __init__(self,w,h,label):
        self.elements=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
            f"<title>{escape(label)}</title>",'<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif">']
    def text(self,x,y,s,size=16,color=INK,anchor="start",weight=400):
        self.elements.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def line(self,x,y,x2,y2,c=LIGHT,width=1,dash="none"):
        self.elements.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def dot(self,x,y,color,rad=4):
        self.elements.append(f'<circle cx="{x}" cy="{y}" r="{rad}" fill="{color}" stroke="white" stroke-width="1"/>')
    def write(self,name):
        from xml.etree import ElementTree as ET
        z=("\n".join(self.elements+["</g></svg>"])+"\n").encode("utf8")
        ET.fromstring(z)
        save(name+".svg",z)


def curves(data):
    fig=Figure(1160,520,"两库在十档定位要求下的细长 AP")
    fig.text(34,42,"细长框在不同定位要求下的 AP",25,weight=600)
    specs=[("base","原版",GRAY,"none"),("off","裸学生",BLUE,"8 4"),("main","完整方法",GREEN,"none")]
    for j,(_,name,c,dash) in enumerate(specs):
        off=686+139*j
        fig.line(off,35,off+36,35,c,3,dash);fig.text(off+43,41,name,16,c)
    for j,ds in enumerate(DATA):
        q=data[ds]["roles"]["best"]["metrics"]["slender"]
        left=80+555*j;top=116
        fig.text(left,89,DS[ds]+"   ·   "+str(q["n"])+" 个细长框",19,weight=600)
        X=lambda i:left+50*i
        Y=lambda y:top+3*(100-y)
        for tick in range(0,101,20):
            fig.line(X(0),Y(tick),X(9),Y(tick))
            fig.text(X(0)-12,Y(tick)+5,str(tick)+"%",14,GRAY,"end")
        for i in range(10):fig.text(X(i),Y(0)+25,f"{.5+.05*i:.2f}",14,GRAY,"middle")
        for key,_,c,dash in specs:
            v=q["traces"][key]
            for i in range(9):fig.line(X(i),Y(v[i]),X(i+1),Y(v[i+1]),c,2.6,dash)
            for i in range(10):fig.dot(X(i),Y(v[i]),c,4.2)
        fig.text(X(4.5),471,"IoU 阈值",16,anchor="middle")
    fig.text(34,502,"全类最佳权重的开发验证。每档按细长真值数加权。GC10 的 66 个细长框中，43 个为焊缝线工艺标记。",15,GRAY)
    fig.write("A_iou")


def forest(data):
    fig=Figure(1160,666,"完整方法相对对照的细长 AP 均差和联合区间")
    fig.text(34,42,"细长 AP50–95 的增量与不确定性",25,weight=600)
    rows=("r0","off","r0_main","transposed","blind","constant","span70","move","quality")
    table=[]
    for ds in DATA:
        p=data[ds]["roles"]["best"]["metrics"]["slender"]
        table.append({"r0":p["diff"],**p["tests"]})
    lo=min(-2,math.floor(min(z[k][1] for z in table for k in rows)/2)*2)
    hi=max(2,math.ceil(max(z[k][2] for z in table for k in rows)/2)*2)
    for i,arm in enumerate(rows):
        y=134+i*48
        fig.text(30,y+5,TAGS[arm],15)
        fig.line(28,y+24,1135,y+24)
    for j,ds in enumerate(DATA):
        x0=177+485*j
        X=lambda x: x0+273*(x-lo)/(hi-lo)
        fig.text(x0,89,DS[ds],19,weight=600)
        fig.text(x0+457,89,"均差 [联合 95% 区间]",15,GRAY,"end")
        for v in range(lo,hi+1,2 if hi-lo<18 else 4):
            fig.line(X(v),110,X(v),544,LIGHT)
            fig.text(X(v),569,str(v),14,GRAY,"middle")
        fig.line(X(0),109,X(0),544,GRAY,1.3,"4 3")
        for i,k in enumerate(rows):
            m,l,h=table[j][k];y=134+i*48
            c=GREEN if l>0 else ORANGE if h<0 else GRAY
            fig.line(X(l),y,X(h),y,c,3)
            for t in (l,h):fig.line(X(t),y-5,X(t),y+5,c,1.6)
            fig.dot(X(m),y,c,5.5)
            fig.text(x0+457,y+5,f"{m:+.2f} [{l:+.2f}, {h:+.2f}]",14,c,"end",600)
    fig.text(34,611,"全类最佳 · 横轴单位为百分点。均差按完整方法减对应对照计算。区间跨零的对照保留灰色。",16,GRAY)
    fig.text(34,642,"来源同步、两侧训练编号独立抽样 5,000 次。开发验证分组受样本构成影响，多组比较没有做多重检验校正。",15,GRAY)
    fig.write("B_controls")


def main():
    global VERIFY
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT and sys.argv[1:] in (["build"],["verify"])
    VERIFY=sys.argv[1]=="verify"
    OUT.mkdir(exist_ok=True)
    data={d:extra(d,formal(d)) for d in DATA}
    note(Path(__file__))
    note(Path(__file__).with_name("dashboard.py"))
    tables(data);curves(data);forest(data)
    manifest=dict(files=OUTPUTS.copy(),inputs=FINGERPRINTS,scope="development and train only")
    save("manifest.json",(json.dumps(manifest,indent=2,sort_keys=True,ensure_ascii=False)+"\n").encode())
    print(OUT,len(OUTPUTS),sha(OUT/"manifest.json"))


if __name__=="__main__": main()
