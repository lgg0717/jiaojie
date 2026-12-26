"""Offline single-image inference at the registered native canvas or square 640."""
from pathlib import Path
import sys,os,argparse,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.steel_v3.device_check import start,E,torch,cv2,np,write
def render(image,rows,labels):
    h,w=image.shape[:2]
    scale=max(1,round(760/max(h,w)))
    im=cv2.resize(image,(w*scale,h*scale),interpolation=cv2.INTER_LINEAR) if scale!=1 else image.copy()
    line=max(2,max(im.shape[:2])//630)
    for z in reversed(rows):
        x1,y1,x2,y2=(np.round(z[:4]*scale)).astype(int)
        k=int(z[5])
        color=(93,213,251) if max(x2-x1,y2-y1)>=4*min(x2-x1,y2-y1) else (192,212,74)
        cv2.rectangle(im,(x1,y1),(x2,y2),color,line,cv2.LINE_AA)
        label=f"{labels[k]} {z[4]:.2f}"
        font=cv2.FONT_HERSHEY_SIMPLEX
        size=max(.45,min(.85,max(im.shape[:2])/1430))
        (tw,th),base=cv2.getTextSize(label,font,size,1)
        x=max(1,min(x1,im.shape[1]-tw-10))
        y=y1-5 if y1>=th+10 else min(im.shape[0]-7,y1+th+6)
        cv2.rectangle(im,(x-1,y-th-5),(x+tw+6,y+4),color,-1)
        cv2.putText(im,label,(x+2,y),font,size,(29,32,37),1,cv2.LINE_AA)
    return im
def main():
    start()
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["neu","gc10"],required=True)
    p.add_argument("--version",default="base")
    p.add_argument("--model",required=True)
    p.add_argument("--seed",default=42,type=int,choices=[42,43,44])
    p.add_argument("--device",choices=["cpu","cuda:0"],default="cpu")
    p.add_argument("--shape",choices=["original","square"],default="original")
    p.add_argument("--precision",choices=["fp32","fp16"],default="fp32")
    p.add_argument("--fast",action="store_true")
    p.add_argument("--threshold",default=.25,type=float)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not __debug__ or Path(a.version).name!=a.version or a.version in (".",".."):
        raise ValueError("Invalid mode")
    dest=a.out.resolve()
    if dest.exists():raise FileExistsError("Use a new output directory")
    frame=cv2.imdecode(np.fromfile(a.image,dtype=np.uint8),cv2.IMREAD_COLOR)
    if frame is None:raise ValueError("Unreadable input")
    folder=E.BUNDLES/a.version/f"{a.dataset}_s{a.seed}"
    if a.fast:E.UN.compile_ext()
    engine=E.Engine(folder,a.model,a.device,a.precision,a.shape,a.fast,True,a.precision=="fp16" and a.fast)
    rows=engine.predict(frame,a.threshold)
    assert np.isfinite(rows).all()
    outputs=[dict(xyxy=[float(v) for v in r[:4]],score=float(r[4]),class_id=int(r[5]),name=engine.names[int(r[5])]) for r in rows]
    meta=dict(input_sha256=E.digest(a.image),manifest=E.digest(folder/"manifest.json"),image_size=frame.shape[:2],
              canvas=engine.hw,model=a.model,dataset=a.dataset,seed=a.seed,version=a.version,threshold=a.threshold,
              precision=a.precision,device=str(engine.device),coordinate_system="original xyxy pixels",
              native_nms=engine.fast,outputs=outputs)
    annotated=render(frame,rows,engine.names)
    ok,data=cv2.imencode(".png",annotated)
    if not ok:raise ValueError("Image encoding failed")
    dest.mkdir(parents=True)
    write(dest/"detections.json",meta)
    with (dest/"detections.png").open("xb") as f:f.write(data)
    print(json.dumps(dict(model=a.model,seed=a.seed,objects=len(outputs),path=str(dest)),ensure_ascii=False))
if __name__=="__main__":main()
