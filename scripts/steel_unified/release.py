"""Local portable six-model inference bundle, explicit source list and clean-process verification."""
from pathlib import Path
import sys,hashlib,json,zipfile,subprocess,os
from importlib.metadata import version
from scripts.steel_v2 import common as C
ROOT=C.ROOT
OUT=ROOT/"reports/steel_unified"
RUN=ROOT/"runs/steel_unified"
DIR=RUN/"offline"
FILE=RUN/"steel_unified.zip"
CODE=["models/__init__.py","models/steel.py","models/regression.py",
      "models/peer/__init__.py","models/peer/network.py","models/section/__init__.py","models/section/filters.py",
      "models/subspace/__init__.py","models/subspace/operators.py","scripts/__init__.py",
      "scripts/steel_unified/infer.py","models/contour_fast/__init__.py","models/contour_fast/native.py",
      "models/contour_fast/scan.cpp",*[f"models/contour/{m}.py" for m in
      ("__init__","axis","evidence","features","forest","fusion","readout","tabular","transverse")],
      *["models/steel_v2/"+m for m in ("compiler.py","depth.cu","native.py","edges.py","priority.py",
      "fast.cpp","runtime.py","spatial.py")],*["models/steel_unified/"+m for m in
      ("encoder.cpp","measure.cpp","native.py","runtime.py","read.py")]]
def fmt(o):return (C.dumps(o)+"\n").encode()
def files():
    x={k:(ROOT/k).read_bytes() for k in CODE}
    for k in ("models/steel_v2","models/steel_unified","scripts/steel_unified"):x[k+"/__init__.py"]=b""
    x["environment.json"]=fmt(dict(python=sys.version.split()[0],packages={k:version(k) for k in
       ("torch","torchvision","numpy","ultralytics","scipy","opencv-python","pyyaml")}))
    x["check.py"]=Path(__file__).with_name("isolate.py").read_bytes()
    x["README.md"]=(OUT/"推理包说明.md").read_bytes()
    decision=OUT/"deploy/decision.json"
    z=C.load(decision)
    assert z["chosen"] in z["eligible"]
    C.check(z["files"])
    x[decision.relative_to(ROOT).as_posix()]=decision.read_bytes()
    for d in ("neu","gc10"):
        assert C.load(OUT/d/"best.json")["decision"]["accepted"]
        for s in C.SEEDS:
            p=RUN/f"bundles/{d}_s{s}"
            a=C.load(p/"manifest.json")
            assert a["seed"]==s and a["dataset"]==d and a["lock"]==C.sha(OUT/"study_lock.json")
            for k,h in a["files"].items():
                assert C.sha(p/k)==h
            for k in ("manifest.json","axis.npz","detector.npz","trees.npz"):x[(p/k).relative_to(ROOT).as_posix()]=(p/k).read_bytes()
    x["SHA256.json"]=fmt({k:hashlib.sha256(b).hexdigest() for k,b in x.items()})
    return x
def write():
    x=files()
    if not FILE.exists():
        with zipfile.ZipFile(FILE,"x",allowZip64=True) as f:
            for k,b in sorted(x.items()):
                f.writestr(zipfile.ZipInfo(k),b,compress_type=zipfile.ZIP_STORED if k.endswith(".npz") else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(FILE) as f:
        assert f.namelist()==sorted(x) and f.testzip() is None
        for k,b in x.items():
            assert f.read(k)==b
            p=(DIR/k).resolve()
            assert p.is_relative_to(DIR)
            if not p.exists():
                p.parent.mkdir(exist_ok=True,parents=True)
                with p.open("xb") as g:g.write(f.read(k))
            assert p.read_bytes()==b
    C.save(OUT/"archive.json",dict(file=FILE,bytes=FILE.stat().st_size,sha256=C.sha(FILE),items=len(x),
                 content=json.loads(x["SHA256.json"])))
    print(FILE,FILE.stat().st_size,len(x),C.sha(FILE),flush=True)
def check():
    cwd=DIR
    env={**os.environ,"YOLO_CONFIG_DIR":str(DIR/"runs/.ultralytics")}
    for mode in ("cpu","cuda"):
        if mode=="cuda":subprocess.run([sys.executable,"-B","-m","models.steel_unified.native"],cwd=cwd,env=env,check=True)
        result=subprocess.run([sys.executable,"-I","-B","check.py"]+(["--fast"] if mode=="cuda" else []),
             cwd=cwd,env=env,capture_output=True,text=True,encoding="utf8",errors="replace")
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        lines=[json.loads(q) for q in result.stdout.splitlines() if q.startswith('{"ds"')]
        assert {q["ds"]+str(q["seed"]) for q in lines}=={d+str(s) for d in C.NAMES for s in C.SEEDS}
        assert all(q["device"].startswith(mode) for q in lines)
        C.save(OUT/f"offline_{mode}.json",dict(archive=C.sha(FILE),self_test=lines,isolated=True,synthetic=True))
        print(mode,len(lines),"isolated OK",flush=True)
if __name__=="__main__":
    C.guard()
    write()
    if sys.argv[1:]==["check"]:check()
