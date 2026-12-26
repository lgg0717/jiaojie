"""Single-image application of the unified numeric bundle. Outputs use original image coordinates."""
import os
os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",YOLO_VERBOSE="false")
from pathlib import Path
import argparse, json,sys
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/"runs/.ultralytics"))
import numpy as np
import cv2,torch
from models.steel_unified import runtime as R

def model(ds,seed=42,fast=False):
    if ds not in R.V.SHAPES or seed not in (42,43,44):raise ValueError("Unsupported ID")
    d=ROOT/"runs/steel_unified/bundles"/f"{ds}_s{seed}"
    if not fast:return R.Detector(d)
    if not torch.cuda.is_available():raise RuntimeError("Use the CPU default on this machine")
    mode=json.loads((ROOT/"reports/steel_unified/deploy/decision.json").read_text("utf8"))["chosen"]
    if mode is None:raise RuntimeError("No shared verified deployment backend")
    if not (R.N.dest()/"build.json").exists():
        raise RuntimeError("Run python -B -m models.steel_unified.native once, or omit --fast")
    return R.Detector(d,"cuda:0",mode,True,True)
def annotated(img,net,rows):
    out=img.copy()
    scale=max(.38,img.shape[1]/1750)
    thick=max(1,round(scale*2))
    for x1,y1,x2,y2,s,c in rows[::-1]:
        color=(69,204,246) if max(x2-x1,y2-y1)>=4*min(x2-x1,y2-y1) else (144,214,66)
        a,b,u,v=map(round,(x1,y1,x2,y2))
        cv2.rectangle(out,(a,b),(u,v),color,thick,cv2.LINE_AA)
        caption=f"{net.names[int(c)]} {s:.2f}"
        (w,h),base=cv2.getTextSize(caption,cv2.FONT_HERSHEY_SIMPLEX,scale,thick)
        tx=max(0,min(out.shape[1]-w-4,a))
        ty=max(h+3,b-3)
        cv2.rectangle(out,(tx,ty-h-3),(tx+w+4,ty+base),(35,35,35),-1)
        cv2.putText(out,caption,(tx+2,ty),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thick,cv2.LINE_AA)
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=("neu","gc10"))
    p.add_argument("image",type=Path)
    p.add_argument("--seed",type=int,choices=(42,43,44),default=42)
    p.add_argument("--threshold",type=float,default=.25)
    p.add_argument("--fast",action="store_true")
    p.add_argument("--out",type=Path,help="A new directory for annotated PNG and JSON")
    a=p.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    bgr=cv2.imdecode(np.fromfile(a.image,dtype=np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:raise ValueError("Image decoding failed")
    net=model(a.dataset,a.seed,a.fast)
    rows=net.predict(bgr,a.threshold)
    obj=dict(image=a.image.name,dataset=a.dataset,seed=a.seed,threshold=a.threshold,accelerated=a.fast,
        detections=[dict(label=net.names[int(r[5])],class_id=int(r[5]),score=float(r[4]),xyxy=r[:4].tolist()) for r in rows])
    text=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)
    if a.out:
        data=cv2.imencode(".png",annotated(bgr,net,rows))[1].tobytes()
        a.out.mkdir(parents=True,exist_ok=False)
        (a.out/"detections.json").write_text(text+"\n",encoding="utf8")
        (a.out/"preview.png").write_bytes(data)
    print(text)
if __name__=="__main__":main()
