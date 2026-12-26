"""Local validation casebook. Link to the original images in place and annotate with SVG overlays."""
from scripts.steel_v2 import common as C
from scripts import metrics as M
from pathlib import Path
from html import escape
from urllib.parse import quote
from collections import Counter
import csv,io,numpy as np

OUT=C.ROOT/"reports/steel_unified"
RUN=C.R/"steel_unified"
def put(path,data):
    b=data.encode("utf8")
    if not path.exists():
        with path.open("xb") as f:f.write(b)
    assert path.read_bytes()==b
def load(arm):
    p=C.R/"gc10_r0_s42/validation/predictions.json.gz" if arm=="r0" else RUN/"gc10/best/s42/unified.json.gz"
    r=C.readgz(p)
    assert r["seed"]==42 and r["dataset"]=="gc10"
    return {a["name"]:a for a in r["frames"]},p
def box(b):
    x,y,r,t=b
    return [max(0,(x-16)*2048/640),max(0,(y-19)*1000/313),min(2048,(r-16)*2048/640),min(1000,(t-19)*1000/313)]
def rect(q,c,extra=""):
    x,y,r,t=q
    if r<=x or t<=y:return ""
    return f'<rect class="{c}" x="{x:.2f}" y="{y:.2f}" width="{r-x:.2f}" height="{t-y:.2f}">{extra}</rect>'
def draw(i,a,b):
    name=i["image"];idx=int(i["index"])
    assert Path(name).name==name and a["targets"]==b["targets"]
    p=C.ROOT/"data/gc10/images/valid"/name
    assert p.resolve()==p and p.is_file()
    gt=box(a["truth"][idx]);x,y,r,t=gt
    xc=(x+r)/2;yc=(y+t)/2
    w=min(2048,max(475,1.56*(r-x),1.56*(t-y)*2.048))
    h=w/2.048
    l=max(0,min(2048-w,xc-w/2));u=max(0,min(1000-h,yc-h/2))
    out=[f'<svg viewBox="{l:.2f} {u:.2f} {w:.2f} {h:.2f}" role="img" aria-label="{escape(name)}"><image href="../../data/gc10/images/valid/{quote(name)}" width="2048" height="1000"/>']
    for frame,arm in ((a,"r0"),(b,"unified")):
        hit=M.match(frame,M.groups(frame)["all"],[.5])[:,0]
        ok=np.asarray(frame["scores"])>=.25
        assert int(idx in hit[ok])==int(i[arm+"_42_iou50"])
        for j,(cl,s) in enumerate(zip(frame["classes"],frame["scores"])):
            if cl!=frame["targets"][idx][0] or s<.25:continue
            q=box(frame["boxes"][j])
            out.append(rect(q,arm,f'<title>{arm} · {s:.3f} · IoU {frame["ious"][idx][j]:.3f}</title>'))
    out.append(rect(gt,"gt","<title>标注</title>")+"</svg>")
    return "".join(out)
def make():
    path=OUT/"gc10/nonweld.csv"
    items=list(csv.DictReader(io.StringIO(path.read_text("utf-8-sig"))))
    assert len(items)==23
    orig,p=load("r0");new,q=load("unified")
    count=Counter();cards=[]
    for i in sorted(items,key=lambda x:(x["label"],x["image"],int(x["index"]))):
        tag={-1:"减",0:"平",1:"增"}[int(np.sign(int(i["change50"])))]
        count[tag]+=1
        name=escape(i["image"])
        hit=f'{i["r0_hits50"]}/3 → {i["unified_hits50"]}/3'
        card=f"""<article class="state{tag}"><h3>{escape(i['label'])} <b>{hit}</b></h3>
        {draw(i,orig[i["image"]],new[i["image"]])}
        <p>{name}　·　标注 {i['index']}　·　长宽比 {float(i['ar']):.1f}</p>
        <small>IoU ≥ 0.75　{i['r0_hits75']}/3 → {i['unified_hits75']}/3　　{'训练已见卷材' if i['seen']=='True' else '未见卷材'}</small></article>"""
        cards.append(card)
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GC10 非焊缝细长缺陷逐框复核</title><style>
*{box-sizing:border-box}body{margin:auto;max-width:1260px;padding:32px 20px 64px;background:#f2f4f7;color:#192b3a;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif}
h1{font-size:clamp(22px,3.5vw,34px);margin:5px 0}p{color:#485c6e;margin:6px 0}header{border-top:4px solid #117366;padding-top:16px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:18px;margin-top:18px}
article{background:white;padding:18px;border:1px solid #dce4e9;border-radius:12px;overflow:hidden}h3{margin:0 0 12px;font-size:18px}b{float:right;font-variant-numeric:tabular-nums;color:#146357}
.state减 b{color:#b34923}.state平 b{color:#66707a}small{color:#57697a}svg{background:#26323c;width:100%;border-radius:5px}rect{vector-effect:non-scaling-stroke;stroke-width:2px;fill:none;pointer-events:stroke}
.gt{stroke:white;stroke-dasharray:6,4}.r0{stroke:#ffad51}.unified{stroke:#34f5c5}
input{accent-color:#117366;margin:15px 5px 0 12px}label{cursor:pointer}
#base:not(:checked)~main .r0,#ours:not(:checked)~main .unified,#gt:not(:checked)~main .gt,#up:not(:checked)~main .state增,#down:not(:checked)~main .state减,#tie:not(:checked)~main .state平{display:none}
</style><header><small>GC10　/　开发验证　/　全部 23 个非焊缝细长框</small><h1>哪些缺陷更容易被检出</h1>
<p>每张卡片对应一个真值框，右上为原版 → 统一版在三个训练种子中的命中次数。采用全类一对一匹配，阈值 0.25，IoU ≥ 0.50。</p>
<p>图中展示固定编号 42 的同类预测，白色虚线为真值。悬停预测框线可查看分数和 IoU。图片直接引用项目内开发图。</p></header>"""
    for k,title in [("base","橙色原版"),("ours","青色统一版"),("gt","真值"),("up",f'增加 {count["增"]}'),("tie",f'不变 {count["平"]}'),("down",f'减少 {count["减"]}')]:
        html+=f'<input type="checkbox" id="{k}" checked><label for="{k}">{title}</label>'
    text=html+"<main>"+"".join(cards)+"</main></html>"
    page=OUT/"非焊缝复核.html"
    put(page,text)
    C.save(OUT/"gallery.json",dict(files=C.hashes([path,p,q,page,Path(__file__)]),cases=23,seed=42,changes=count))
    print(page,count)
if __name__=="__main__":C.guard();make()
