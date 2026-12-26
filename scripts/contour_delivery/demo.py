"""Offline detector demo. Reads only named local development images. No annotation files or teacher."""
from pathlib import Path
import argparse,base64,json,html,time,sys
from datetime import datetime
from models.contour_runtime import Detector,SHAPES,cv2,np,torch,sha

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/"runs"
PARTS={"neu":("train","val"),"gc10":("train","valid")}


def paths(ds,part,names,count):
    if part not in PARTS[ds]: raise ValueError(f"Allowed parts for {ds} are {PARTS[ds]}")
    folder=ROOT/"data"/ds/"images"/part
    if not names:
        # Sample by a fixed pseudorandom order independent of detector output.
        names=np.random.default_rng(20261223).permutation(sorted(p.name for p in folder.glob("*.jpg")))[:count].tolist()
    if not names: raise ValueError(f"No development JPEG files in {folder}")
    if len(names)>8 or len(names)!=len(set(names)): raise ValueError("Expected 1 to 8 distinct filenames")
    files=[]
    for n in names:
        p=folder/n
        if Path(n).name!=n or p.suffix!=".jpg" or p.resolve()!=p or not p.is_file(): raise ValueError("Invalid development image")
        files.append(p)
    return files


def render(meta,photos,threshold):
    # Preserve JPEGs verbatim. Geometry is an independent SVG layer, with no raster edits.
    encoded=json.dumps(dict(meta=meta,photos=photos),ensure_ascii=False,allow_nan=False).replace("<","\\u003c")
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>钢材表面检测 · 本地推理</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1280px;padding:28px 4%;background:#f4f6f6;color:#142734;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif}
header,section,nav{display:flex;align-items:center;justify-content:space-between;gap:18px;flex-wrap:wrap}
h1{font-size:28px;letter-spacing:.015em;margin:5px 0}small,footer{font-size:13px;color:#51616c}b{color:#086957}
section{margin:18px 0;border:1px solid #d6e1e2;background:white;padding:18px;border-radius:10px}label{display:flex;gap:13px;align-items:center}
input{accent-color:#00786c}input[type=range]{width:170px}button{color:#155a55;border:1px solid #acd3cc;border-radius:5px;background:#f6faf9;padding:7px 15px;cursor:pointer}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,410px),1fr));gap:18px}
article{border-radius:10px;padding:15px;background:white;border:1px solid #d6e1e2;min-width:0}article nav{font-size:14px;overflow-wrap:anywhere;margin-bottom:11px}
.view{position:relative;background:#172831;line-height:0;border-radius:4px;overflow:hidden}img{width:100%;display:block}svg{position:absolute;inset:0;width:100%;height:100%}
ol{display:flex;gap:8px;flex-wrap:wrap;padding:0;margin:12px 0 0;list-style:none;max-height:130px;overflow:auto}li{background:#eff7f6;border-radius:4px;border-left:4px solid;padding:3px 7px;font:13px/1.5 Consolas,monospace}
footer{margin-top:20px}output{font-variant-numeric:tabular-nums;font-weight:600;width:45px}
</style>
<header><div><small id="ds"></small><h1>钢材表面缺陷检测</h1></div><b id="total"></b></header>
<section><label>显示阈值 <input id="th" type="range" min="0.001" max="1" step="0.001"><output id="v"></output></label><label><input type="checkbox" id="show" checked>显示预测框</label><button id="reset">还原初始阈值</button></section>
<main id="grid"></main><footer>仅展示本地开发图的模型预测，不读取标注。调节阈值只影响显示，不会重新训练或改变原始检测文件。坐标按原图边界裁剪。</footer>
<script id="data" type="application/json">__DATA__</script>
<script>
const {meta,photos}=JSON.parse(document.getElementById('data').textContent),get=id=>document.getElementById(id);
const colors=['#2bfdd1','#ffd657','#fd8dc5','#8ce3ff','#ffc0aa','#b4f97c','#ccacff','#fdf990','#92f9ff','#ff9e5c'];
const init=__THRESHOLD__;get('th').value=init;
get('ds').textContent=meta.dataset.toUpperCase()+'  /  '+meta.part+'  ·  s'+meta.seed+'  ·  '+meta.device+'  ·  FP32';
for(const [i,f] of photos.entries()){
 const card=document.createElement('article');card.innerHTML='<nav><strong></strong><b></b></nav><div class="view"><img alt="原图"><svg></svg></div><ol></ol>';
 card.querySelector('strong').textContent=f.name;card.querySelector('img').src='data:image/jpeg;base64,'+f.jpeg;
 card.querySelector('svg').setAttribute('viewBox','0 0 '+f.width+' '+f.height);get('grid').appendChild(card);
}
function draw(){
 const th=+get('th').value;get('v').textContent=th.toFixed(3);let total=0;
 for(const [i,p] of photos.entries()){
  const card=get('grid').children[i],svg=card.querySelector('svg'),list=card.querySelector('ol');
  const boxes=p.rows.filter(r=>r[4]>=th);total+=boxes.length;card.querySelector('b').textContent=boxes.length+' 个框';
  svg.replaceChildren();list.replaceChildren();
  for(const [j,r] of boxes.entries()){
    const [x,y,rgt,bot,score,cls]=r,color=colors[cls],item=document.createElement('li');
    item.textContent=(j+1)+' '+meta.names[cls]+' '+score.toFixed(3);item.style.borderColor=color;list.appendChild(item);
    if(!get('show').checked) continue;
    const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');
    for(const [k,z] of Object.entries({x,y,width:rgt-x,height:bot-y,stroke:color,fill:'none','stroke-width':2,'vector-effect':'non-scaling-stroke'}))rect.setAttribute(k,z);
    const tip=document.createElementNS('http://www.w3.org/2000/svg','title');tip.textContent=item.textContent;rect.appendChild(tip);svg.appendChild(rect);
  }
 }
 get('total').textContent=photos.length+' 张图 · '+total+' 个预测框';
}
get('th').oninput=draw;get('show').onchange=draw;get('reset').onclick=()=>{get('th').value=init;draw()};draw();
</script></html>""".replace("__DATA__",encoded).replace("__THRESHOLD__",str(threshold))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=PARTS)
    parser.add_argument("--part",default="train",choices=("train","val","valid"))
    parser.add_argument("--seed",type=int,default=42,choices=(42,43,44))
    parser.add_argument("--device",choices=("cpu","cuda:0","auto"),default="auto")
    parser.add_argument("--threshold",type=float,default=.25)
    parser.add_argument("--count",type=int,choices=range(1,9),default=4)
    parser.add_argument("--image",action="append",help="An exact .jpg name within the selected development folder.")
    args=parser.parse_args()
    if not .001<=args.threshold<=1.: parser.error("Threshold must be in [0.001, 1]")
    torch.set_num_threads(2);cv2.setNumThreads(1)
    ds=args.dataset
    device=("cuda:0" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    src=paths(ds,args.part,args.image,args.count)
    bundle=RUNS/"contour_packages"/f"{ds}_s{args.seed}_best"
    detector=Detector(bundle,device)
    assert detector.ds==ds and detector.meta["seed"]==args.seed and detector.meta["role"]=="best"
    photos=[cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR) for p in src]
    rows=detector.predict(photos)
    results=[]
    for p,x,z in zip(src,photos,rows,strict=True):
        results.append(dict(name=p.name,sha256=sha(p),height=x.shape[0],width=x.shape[1],rows=z.tolist()))
    meta=dict(dataset=ds,seed=args.seed,part=args.part,device=device,names=detector.names,
              manifest=sha(bundle/"manifest.json"),cutoff=.001,display=args.threshold,
              fields=["x0","y0","x1","y1","score","class"],coordinates="original pixels, clipped")
    out=RUNS/"contour_demo"/(ds+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    (out/"detections.json").write_text(json.dumps(dict(meta=meta,photos=results),indent=2,allow_nan=False),encoding="utf8")
    frames=[dict(y,jpeg=base64.b64encode(p.read_bytes()).decode("ascii")) for y,p in zip(results,src,strict=True)]
    (out/"index.html").write_text(render(meta,frames,args.threshold),encoding="utf8")
    print(out/"index.html",flush=True)
    print(out/"detections.json",flush=True)


if __name__=="__main__": main()
