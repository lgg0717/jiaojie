"""Frozen cross-dataset evaluation on the external Severstal steel set."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, io, json, math, os, requests, zipfile, sys
from pathlib import Path
import cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs/steel_v3/external/severstal_v1"
URL = "https://huggingface.co/datasets/rohanath/severstal-steel-detection/resolve/main/Severstal%20Steel%20Defect%20Detection.zip?download=true"
SIZE = 2568669047
SOURCE_COMMIT = "65ba215610355a087673967cba9b36c48cad0aad"
PREFIX = "severstal-steel-defect-detection/"
TILE_W, TILE_H, STRIDE = 512, 256, 384
TILE_X = (0, 384, 768, 1088)
IOUS = np.arange(.50, .951, .05, dtype=np.float32)

class RemoteReader(io.RawIOBase):
    def __init__(self, url=URL, size=SIZE, chunk=4_000_000):
        self.url, self.size, self.chunk = url, size, chunk
        self.pos, self.cache = 0, {}
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        if whence == 0: p = offset
        elif whence == 1: p = self.pos + offset
        elif whence == 2: p = self.size + offset
        else: raise ValueError(whence)
        if p < 0: raise ValueError(p)
        self.pos = p
        return p
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0: return b""
        start, end, out = self.pos, self.pos + n, bytearray()
        cur = start
        while cur < end:
            block = (cur // self.chunk) * self.chunk
            stop = min(self.size, block + self.chunk)
            if block not in self.cache:
                last = None
                for attempt in range(4):
                    try:
                        r = requests.get(self.url, headers={"Range": f"bytes={block}-{stop-1}"}, timeout=180)
                        if r.status_code == 206:
                            last = r.content
                            break
                        last = RuntimeError((r.status_code, r.headers.get("content-range")))
                    except Exception as exc:
                        last = exc
                if isinstance(last, Exception): raise last
                if len(last) != stop - block: raise RuntimeError((block, stop, len(last)))
                self.cache[block] = last
            data = self.cache[block]
            lo, hi = cur - block, min(len(data), end - block)
            out.extend(data[lo:hi])
            cur = block + hi
        self.pos = end
        return bytes(out)

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
def write_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")

def clean_name(n, part):
    return n.startswith(PREFIX + part) and "/._" not in n and n.lower().endswith(".jpg")

def parse_label(text, width=1600, height=256):
    out = []
    for line in text.decode("utf8").splitlines():
        q = line.strip().split()
        if len(q) != 5: continue
        cls, xc, yc, w, h = map(float, q)
        x1, x2 = (xc - w / 2) * width, (xc + w / 2) * width
        y1, y2 = (yc - h / 2) * height, (yc + h / 2) * height
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 > x1 and y2 > y1: out.append([int(cls), float(x1), float(y1), float(x2), float(y2)])
    return np.asarray(out, dtype=np.float32).reshape(-1, 5)

def prepare():
    if OUT.exists(): raise FileExistsError(f"Use a new output directory: {OUT}")
    with zipfile.ZipFile(RemoteReader()) as z:
        names = z.namelist()
        images = sorted(n for n in names if clean_name(n, "train/images/"))
        labels = {Path(n).stem: n for n in names if n.startswith(PREFIX + "train/labels/") and "/._" not in n and n.endswith(".txt")}
        positives, empties = [], []
        for n in images:
            lab = z.read(labels[Path(n).stem]) if Path(n).stem in labels else b""
            (positives if lab.strip() else empties).append((n, lab))
        empty_take = min(1000, len(empties))
        selected = positives + [(n, b"") for n in empties[:empty_take]]
        selected.sort(key=lambda t: Path(t[0]).name)
        if len(selected) != len(positives) + empty_take: raise ValueError("external selection is incomplete")
        root = OUT / "images"
        labroot = OUT / "labels"
        root.mkdir(parents=True)
        labroot.mkdir(parents=True)
        records = []
        for i, (src, lab) in enumerate(selected, 1):
            name = Path(src).name
            data = z.read(src)
            (root / name).write_bytes(data)
            (labroot / (Path(name).stem + ".txt")).write_bytes(lab)
            gt = parse_label(lab)
            records.append(dict(name=name, source_path=src, image_sha256=sha_bytes(data), label_sha256=sha_bytes(lab),
                                gt_count=int(len(gt)), gt_slender=int(sum(max(x[3]-x[1], x[4]-x[2]) >= 4*min(x[3]-x[1], x[4]-x[2]) for x in gt))))
            if i % 250 == 0: print("prepared", i, "/", len(selected), flush=True)
        doc = dict(format="external-steel-v1", source=dict(url=URL,commit=SOURCE_COMMIT,archive_bytes=SIZE,
                 archive_sha256="not_downloaded_as_a_whole",dataset="Severstal Steel Defect Detection",
                 citation="Alexey Grishin et al., Severstal: Steel Defect Detection, Kaggle, 2019"),
                 selection=dict(all_nonempty_labels=True, empty_images=1000, order="filename ascending after selection",
                               count=len(records),positive=sum(r["gt_count"]>0 for r in records),negative=sum(r["gt_count"]==0 for r in records),empty_take=empty_take),
                 geometry=dict(image_size=[1600,256],tile_size=[TILE_W,TILE_H],tile_x=list(TILE_X),stride=STRIDE),
                 files=records)
        write_new(OUT / "manifest.json", doc)
        print(json.dumps(dict(count=len(records),positive=doc["selection"]["positive"],negative=doc["selection"]["negative"]), ensure_ascii=False))

def load_manifest():
    m = json.loads((OUT / "manifest.json").read_text("utf8"))
    assert m["format"] == "external-steel-v1"
    return m

def nms_classless(rows, iou=.5):
    rows = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    if not len(rows): return rows
    rows = rows[np.argsort(-rows[:, 4], kind="stable")]
    keep = []
    while len(rows):
        a = rows[0]; keep.append(a); rows = rows[1:]
        if not len(rows): break
        x1 = np.maximum(a[0], rows[:, 0]); y1 = np.maximum(a[1], rows[:, 1])
        x2 = np.minimum(a[2], rows[:, 2]); y2 = np.minimum(a[3], rows[:, 3])
        inter = np.maximum(0, x2-x1) * np.maximum(0, y2-y1)
        aa = max(0, a[2]-a[0])*max(0, a[3]-a[1])
        bb = np.maximum(0, rows[:,2]-rows[:,0])*np.maximum(0, rows[:,3]-rows[:,1])
        ov = inter / np.maximum(1e-9, aa + bb - inter)
        rows = rows[ov < iou]
    return np.asarray(keep, dtype=np.float32).reshape(-1, 6)

@torch.inference_mode()
def predict_image(engine, path):
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (256,1600): raise ValueError((path, None if frame is None else frame.shape))
    rows = []
    for x0 in TILE_X:
        tile = frame[:, x0:x0+TILE_W]
        raw = cv2.resize(tile, (2048,1000), interpolation=cv2.INTER_LINEAR)
        q = engine.predict(raw, threshold=.001)
        if len(q):
            q = q.copy()
            q[:, [0,2]] = q[:, [0,2]] * (TILE_W / 2048.) + x0
            q[:, [1,3]] = q[:, [1,3]] * (TILE_H / 1000.)
            rows.append(q)
    if not rows: return np.empty((0,6), np.float32)
    q = np.concatenate(rows, 0)
    q[:,0::2] = np.clip(q[:,0::2],0,1600); q[:,1::2] = np.clip(q[:,1::2],0,256)
    return nms_classless(q, .5)

def ious(a, b):
    if not len(a) or not len(b): return np.zeros((len(a),len(b)),np.float32)
    x1=np.maximum(a[:,None,0],b[None,:,0]);y1=np.maximum(a[:,None,1],b[None,:,1])
    x2=np.minimum(a[:,None,2],b[None,:,2]);y2=np.minimum(a[:,None,3],b[None,:,3])
    inter=np.maximum(0,x2-x1)*np.maximum(0,y2-y1)
    aa=np.maximum(0,a[:,2]-a[:,0])*np.maximum(0,a[:,3]-a[:,1])
    bb=np.maximum(0,b[:,2]-b[:,0])*np.maximum(0,b[:,3]-b[:,1])
    return inter/np.maximum(1e-9,aa[:,None]+bb[None,:]-inter)

def integrate(tp, total):
    if total == 0: return float("nan")
    tp=np.asarray(tp,np.float64);rec=np.cumsum(tp)/total;prec=np.cumsum(tp)/np.arange(1,len(tp)+1)
    mrec=np.r_[0.,rec,1.];mpre=np.r_[1.,prec,0.]
    for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
    grid = np.linspace(0,1,101)
    return float(np.trapezoid(np.interp(grid,mrec,mpre),grid))

def group_ap(frames, group):
    total=sum(int(np.asarray(f["gt"])[...,0].size) for f in frames)
    # GT is [class,x1,y1,x2,y2]. Select all or AR>=4.
    selected=[]; total=0
    for f in frames:
        gt=np.asarray(f["gt"],np.float32).reshape(-1,5)
        wh=gt[:,3:5]-gt[:,1:3]
        mask=np.ones(len(gt),bool) if group=="all" else (np.maximum(wh[:,0],wh[:,1])>=4*np.minimum(wh[:,0],wh[:,1]))
        selected.append(mask);total+=int(mask.sum())
    aps=[]
    for thr in IOUS:
        pool=[]
        for i,f in enumerate(frames):
            p=np.asarray(f["pred"],np.float32).reshape(-1,6)
            for j in range(len(p)): pool.append((float(p[j,4]),i,j))
        pool.sort(key=lambda x:(-x[0],x[1],x[2]))
        used=[np.zeros(len(np.asarray(f["gt"]).reshape(-1,5)),bool) for f in frames]
        tp=[]
        for score,i,j in pool:
            gt=np.asarray(frames[i]["gt"],np.float32).reshape(-1,5); keep=selected[i]
            cand=np.flatnonzero(keep & ~used[i])
            if len(cand):
                ov=ious(gt[cand,1:5],np.asarray(frames[i]["pred"],np.float32)[j:j+1,:4])[:,0]
                k=int(cand[int(np.argmax(ov))])
                if float(ov.max())>=thr: used[i][k]=True;tp.append(1);continue
            tp.append(0)
        aps.append(integrate(tp,total))
    return dict(ap50_95=float(np.nanmean(aps)),ap50=float(aps[0]),ap75=float(aps[5]),gt=int(total))

def fixed_recall(frames, group, conf=.25, thr=.5):
    vals=[]
    for f in frames:
        gt=np.asarray(f["gt"],np.float32).reshape(-1,5);p=np.asarray(f["pred"],np.float32).reshape(-1,6)
        wh=gt[:,3:5]-gt[:,1:3];keep=np.ones(len(gt),bool) if group=="all" else np.maximum(wh[:,0],wh[:,1])>=4*np.minimum(wh[:,0],wh[:,1])
        gt=gt[keep];p=p[p[:,4]>=conf]
        ov=ious(gt[:,1:5],p[:,:4]);used=np.zeros(len(gt),bool);hit=0
        for j in np.argsort(-p[:,4],kind="stable"):
            cand=np.flatnonzero(~used)
            if len(cand) and float(ov[cand,j].max())>=thr: used[cand[int(np.argmax(ov[cand,j]))]]=True;hit+=1
        vals.append(hit/max(1,len(gt)))
    return np.asarray(vals,np.float32)

def bootstrap_delta(a,b,seed=20261225,n=5000):
    rng=np.random.default_rng(seed);d=np.asarray(b)-np.asarray(a); means=[]
    for _ in range(n): means.append(float(d[rng.integers(0,len(d),len(d))].mean()))
    return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]

def run(args):
    m=load_manifest(); files=m["files"]
    if args.limit: files=files[:args.limit]
    folder=ROOT/f"runs/steel_v3/devices/gain/gc10_s{args.seed}"
    from models.steel_v3.deploy import Engine
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=args.device
    engine=Engine(folder,args.arm,device,"fp32","original",False,True,False)
    frames=[]
    for i,rec in enumerate(files,1):
        gt=parse_label((OUT/"labels"/(Path(rec["name"]).stem+".txt")).read_bytes())
        pred=predict_image(engine,OUT/"images"/rec["name"])
        frames.append(dict(name=rec["name"],gt=gt.tolist(),pred=pred.tolist()))
        if i%100==0: print("inferred",i,"/",len(files),flush=True)
    result=dict(format="external-pred-v1",dataset="Severstal",arm=args.arm,seed=args.seed,limit=args.limit or len(files),
                protocol=load_manifest()["geometry"],frames=frames,metrics={g:group_ap(frames,g) for g in ("all","slender")},
                recall25={g:fixed_recall(frames,g).tolist() for g in ("all","slender")})
    out=OUT/"predictions"/f"{args.arm}_s{args.seed}{'_smoke'+str(args.limit) if args.limit else ''}.json.gz"
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    with gzip.open(out,"wt",encoding="utf8",newline="\n") as f: json.dump(result,f,ensure_ascii=False,allow_nan=False)
    print(json.dumps({"arm":args.arm,"seed":args.seed,"frames":len(frames),"metrics":result["metrics"],"path":str(out)},ensure_ascii=False))

def main():
    p=argparse.ArgumentParser();p.add_argument("task",choices=("prepare","run"));p.add_argument("--arm",choices=("r0","student","gain"));p.add_argument("--seed",type=int,choices=(42,43,44));p.add_argument("--device",default="cuda:0",choices=("cpu","cuda:0"));p.add_argument("--limit",type=int)
    a=p.parse_args()
    if a.task=="prepare": prepare()
    else:
        if a.arm is None or a.seed is None: raise ValueError("run needs arm and seed")
        run(a)
if __name__=="__main__": main()
