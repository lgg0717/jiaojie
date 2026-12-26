"""Predeclared development-only perturbations. Never opens other data splits."""
from scripts.steel_v3 import verify_device as V
from scripts.steel_v3.verify_device import D,C,R,A,S,ST,E
from pathlib import Path
import hashlib,csv,sys,gc,cv2,torch,numpy as np
from scripts.steel_v3.export_tables import save_csv

DOC=C.ROOT/"reports/steel_v3/开发集成像敏感性预设.md"
CONDITIONS=("clean","contrast","illumination","blur_x","blur_y","jpeg","noise")
LIBS=("neu","gc10")
ARMS=("r0","student","unified")
def modify(img,ds,name,kind):
    assert kind in CONDITIONS and ds in LIBS and img.dtype==np.uint8 and img.ndim==3
    if kind=="clean":return img
    h,w,_=img.shape
    if kind=="jpeg":
        ok,b=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,55])
        assert ok
        return cv2.imdecode(b,cv2.IMREAD_COLOR)
    pixels=img.astype(np.float64)
    if kind=="contrast":res=128+.65*(pixels-128)
    elif kind=="illumination":res=pixels+np.linspace(-32,32,w)[None,:,None]
    elif kind in ("blur_x","blur_y"):
        k=(5,1) if kind=="blur_x" else (1,5)
        res=cv2.blur(pixels,k,borderType=cv2.BORDER_REFLECT_101)
    else:
        key=hashlib.sha256(f"{ds}|{name}|steel-v3-noise".encode("utf8")).digest()[:8]
        rng=np.random.Generator(np.random.PCG64(int.from_bytes(key,"little",signed=False)))
        res=pixels+rng.normal(0.,6.,(h,w,1))
    return np.rint(res).clip(0,255).astype(np.uint8)
def folder(ver):
    assert ver.isalnum()
    return C.ROOT/"reports/steel_v3"/ver/"imaging",C.R/"steel_v3"/ver/"imaging"

def manifest(ver):
    d,r=folder(ver)
    assert not r.exists()
    items=[DOC,Path(__file__),Path(V.__file__),Path(D.__file__),Path(E.__file__),Path(R.__file__),
        Path(C.__file__),C.ROOT/"scripts/steel_v3/export_tables.py"]
    for ds in LIBS:
        f=d.parent/ds/"formal.json";doc=C.load(f)
        assert doc["decision"]["accepted"] and doc["development_only"]
        C.check(doc["files"]);V.check(ds,ver)
        tab=V.paths(ds,ver)[0]
        C.check(C.load(tab/"accuracy.json")["files"]);items.extend([f,tab/"lock.json",tab/"accuracy.json"])
        f=S.check_reference(ds,42,"best")
        assert len(f["frames"])==dict(neu=144,gc10=230)[ds]
        for q in f["frames"]:
            p=C.ROOT/f"data/{ds}/images"/("val" if ds=="neu" else "valid")/q["name"]
            assert p.resolve().parent==p.parent and p.is_file()
            items.append(p)
    C.lock(d/"lock.json",items,conditions=CONDITIONS,seeds=C.SEEDS,methods=(*ARMS,ver),
        batch=1,precision="fp32",shape="original",libraries=LIBS,
        device=D.environment("cuda:0"),development_only=True,version=ver)
def stream(ds,ver,kind):
    ref=S.check_reference(ds,42,"best")
    l,t,r,b=C.WINDOW[ds];frames=[];dig=[]
    for frame in ref["frames"]:
        n=frame["name"];img=A.get(ds,n)
        cut=modify(cv2.resize(img,(r-l,b-t),interpolation=cv2.INTER_LINEAR),ds,n,kind)
        assert cut.shape==(b-t,r-l,3) and cut.dtype==np.uint8
        dig.append(dict(name=n,sha=hashlib.sha256(cut.tobytes()).hexdigest()))
        frames.append(cut)
    return frames,dig
@torch.inference_mode()
def forward(ds,ver,method,s,kind,frames,meta):
    d,r=folder(ver)
    dst=r/ds/kind/f"{method}_s{s}.json.gz"
    log=dst.with_suffix(".receipt")
    if log.exists():
        assert C.load(log)["sha256"]==C.sha(dst)
        return
    ref=S.check_reference(ds,s,"best")
    assert [f["name"] for f in ref["frames"]]==[f["name"] for f in meta]
    m=E.Engine(E.BUNDLES/ver/f"{ds}_s{s}",method,"cuda:0","fp32","original",True,True,False)
    assert m.pre and m.graph
    l,t,h,b=m.window;results=[]
    for i,a in enumerate(frames):
        m.rgb_np[t:b,l:h]=a
        m.image.copy_(m.rgb,non_blocking=True)
        m.pre.replay();x=m.prepared
        y=m.forward(x)
        z=m.postprocess(y,x).copy()
        results.append(z)
    if kind=="clean":
        clean=V.path(ds,ver,"original",method,s,"fp32")[1]
        A.exact(results,S.as_rows(C.readgz(clean)))
    source=E.digest(m.folder/"manifest.json")
    record=R.save(dst,d/"lock.json",ref,results,f"image_{ds}_{method}_{s}_{kind}",source)
    C.save(log,dict(dataset=ds,seed=s,method=method,condition=kind,n=len(frames),sha256=C.sha(dst),
        bundle=source,reference_checked=kind=="clean",lock=C.sha(d/"lock.json")))
    print(ds,kind,method,s,round(float(np.mean(record["native_ap"]))*100,3),flush=True)
def metrics(q):
    a=ST.M.group_metrics(q,"all")[0];s=ST.M.group_metrics(q,"slender")[0];o=ST.M.group_metrics(q,"other")[0]
    n=len(q["frames"])
    detections=sum(int((np.asarray(f["scores"],np.float32)>=.25).sum()) for f in q["frames"])
    return dict(slender=100*s["weighted_ap"],all=100*a["macro_ap"],residual=100*s["without_dominant"],
        other=100*o["weighted_ap"],recall=100*a["r50"],false_per_image=(detections-a["tp_at_025"])/n)
def execute(ver,ds,verify):
    assert ds in LIBS
    d,r=folder(ver);lock=d/"lock.json";cfg=C.load(lock);C.check(cfg["files"]);V.check(ds,ver)
    assert cfg["version"]==ver and cfg["conditions"]==list(CONDITIONS) and cfg["methods"]==[*ARMS,ver]
    table=[];files=[lock];group={}
    if not verify:E.UN.compile_ext()
    for kind in CONDITIONS:
        frames,meta=stream(ds,ver,kind)
        check=d/f"{ds}_{kind}.json"
        C.save(check,meta);files.append(check)
        for method in cfg["methods"]:
            values=[]
            for s in C.SEEDS:
                if not verify:
                    forward(ds,ver,method,s,kind,frames,meta)
                    gc.collect();torch.cuda.empty_cache()
                dst=r/ds/kind/f"{method}_s{s}.json.gz"
                log=dst.with_suffix(".receipt")
                val=C.load(log)
                assert val["lock"]==C.sha(lock) and val["sha256"]==C.sha(dst)
                assert val["bundle"]==C.sha(V.name(ds,ver,s)/"manifest.json")
                q=C.readgz(dst)
                assert q["dataset"]==ds and q["seed"]==s and q["student_sha256"]==val["bundle"]
                z=metrics(q)
                if kind=="clean":assert val["reference_checked"]
                values.append(z);files.extend([log,dst])
                table.append(dict(dataset=ds,condition=kind,method=method,seed=s,**z))
            group[kind,method]={k:float(np.mean([v[k] for v in values])) for k in values[0]}
        del frames
    brief=[]
    for (cond,m),row in group.items():
        brief.append(dict(dataset=ds,condition=cond,method=m,**row,
             **{k+"_from_clean":u-group["clean",m][k] for k,u in row.items()},
             **{k+"_over_r0":u-group[cond,"r0"][k] for k,u in row.items()},
             **{k+"_over_student":u-group[cond,"student"][k] for k,u in row.items()}))
    for tag,v in (("individual",table),("mean",brief)):
        p=d/f"{ds}_{tag}.csv";save_csv(p,v);files.append(p)
    C.save(d/f"{ds}_manifest.json",dict(dataset=ds,version=ver,files=C.hashes(files)))
    print(ds,len(table),"measurements checked",flush=True)
if __name__=="__main__":
    C.guard();D.start()
    if sys.argv[1]=="lock":manifest(sys.argv[2])
    elif sys.argv[1] in ("run","verify"):execute(*sys.argv[2:],sys.argv[1]=="verify")
    else:raise ValueError(sys.argv[1])
