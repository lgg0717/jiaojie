"""Re-run the release against previously recorded development detections, with no training imports."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
REPORT = ROOT/"reports/contour_delivery"
DIR = ROOT/"runs/contour_release/steel_inference"
PART = {"neu":"val", "gc10":"valid"}


def sha(f):
    with f.open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()


def load(f):
    return json.loads(f.read_text("utf-8"))


def check_location():
    assert sys.flags.isolated and Path.cwd()==DIR.resolve() and not str(ROOT) in sys.path
    sys.path.insert(0,str(DIR))
    os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",YOLO_VERBOSE="false",
                      YOLO_CONFIG_DIR=str(DIR/"runs/.ultralytics"))
    proof=load(REPORT/"portable.json")
    assert proof["isolated"] and proof["sha256"]==sha(ROOT/proof["archive"])
    assert sha(DIR/"SHA256.json")==proof["index"]
    for file,digest in load(DIR/"SHA256.json").items():
        f=DIR/file
        assert f.resolve()==f and f.is_relative_to(DIR) and digest==sha(f)
    return proof


def infer(rt,ds,seed):
    np,cv2=rt.np,rt.cv2
    name=f"{ds}_s{seed}_best"
    source=load(REPORT/(name+".json"))
    file=ROOT/f"runs/contour_{ds}_main_s{seed}/best/predictions.json.gz"
    assert sha(file)==source["reference"] and source["exact"]
    with gzip.open(file,"rt",encoding="utf-8") as stream: data=json.load(stream)
    package=DIR/f"runs/contour_packages/{name}"
    assert sha(package/"manifest.json")==source["manifest"]
    net=rt.Detector(package,"cuda:0")
    assert net.ds==ds and net.names==data["names"] and net.meta["seed"]==seed
    assert data["sha256"]==net.meta["deployment"]
    def image(f):
        p=ROOT/"data"/ds/"images"/PART[ds]/f["name"]
        assert Path(f["name"]).name==f["name"] and p.suffix==".jpg" and p.resolve()==p
        im=cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR)
        return im
    h,w=rt.SHAPES[ds][0]
    total=shown=0
    digest=hashlib.sha256()
    assert len(data["frames"])==source["frames"]==dict(neu=144,gc10=230)[ds]
    for start in range(0,source["frames"],8):
        part=data["frames"][start:start+8]
        actual=net.predict([image(f) for f in part],threshold=.001)
        for f,y in zip(part,actual,strict=True):
            ref=np.column_stack((np.asarray(f["boxes"]).reshape(-1,4),f["scores"],f["classes"])).astype(np.float32)
            total+=len(ref)
            ref=ref[ref[:,4]>=.001].copy()
            top,bottom={"neu":(16,656),"gc10":(19,332)}[ds]
            ref[:,[0,2]]=np.clip((ref[:,[0,2]].astype(np.float64)-16)*(w/640),0,w)
            ref[:,[1,3]]=np.clip((ref[:,[1,3]].astype(np.float64)-top)*(h/(bottom-top)),0,h)
            ref=ref[(ref[:,2]>ref[:,0])&(ref[:,3]>ref[:,1])]
            np.testing.assert_array_equal(y,ref)
            assert y.dtype==np.float32 and np.isfinite(y).all()
            digest.update(f["name"].encode("utf-8")+b"\0"+y.tobytes())
            shown+=len(y)
    assert total==source["boxes"]
    print("isolated",name,source["frames"],total,shown,digest.hexdigest(),flush=True)
    return dict(frames=source["frames"],before_clip=total,public_api_rows=shown,display_threshold=.001,
                display_sha256=digest.hexdigest(),reference=source["reference"],manifest=source["manifest"])


def worker():
    proof=check_location()
    from models import contour_runtime as rt
    rt.torch.set_num_threads(2)
    rt.cv2.setNumThreads(1)
    items={f"{ds}_{s}":infer(rt,ds,s) for ds in PART for s in (42,43,44)}
    modules={}
    for name,m in list(sys.modules.items()):
        if name.split(".")[0] in ("models","scripts"):
            assert name.split(".")[0]=="models"
            p=Path(m.__file__).resolve()
            assert p.is_relative_to(DIR)
            modules[p.relative_to(DIR).as_posix()]=sha(p)
    assert "models/contour_runtime.py" in modules
    info=dict(models=items,release=proof["sha256"],isolated=True,modules=modules,batch=8,
              backend=rt.torch.cuda.get_device_name(),precision="FP32",source=sha(HERE),exact=True)
    dst=REPORT/"isolated.json"
    if not dst.exists():
        with dst.open("x",encoding="utf8") as stream: json.dump(info,stream,sort_keys=True,indent=2)
    assert load(dst)==info


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode
    if sys.argv[1:]==["worker"]: worker()
    else:
        assert not sys.argv[1:] and Path.cwd()==ROOT
        subprocess.run([sys.executable,"-B","-I",str(HERE),"worker"],cwd=DIR,check=True)
