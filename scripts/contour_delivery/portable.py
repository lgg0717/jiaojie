"""Deterministic local inference-only zip with strict allowlist and isolated six-model smoke test."""
from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import sys
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
RUNS=ROOT/"runs"
BASE=RUNS/"contour_release"
OUT=ROOT/"reports/contour_delivery"
ZIP=BASE/"steel_inference.zip"
DIR=BASE/"steel_inference"
CODE=("models/__init__.py","models/steel.py","models/regression.py","models/contour_runtime.py",
      "models/peer/__init__.py","models/peer/network.py","models/section/__init__.py","models/section/filters.py",
      "models/subspace/__init__.py","models/subspace/operators.py","scripts/__init__.py",
      "scripts/contour_delivery/__init__.py","scripts/contour_delivery/demo.py","scripts/contour_delivery/compile_cpu.py",
      "models/contour_fast/__init__.py","models/contour_fast/native.py","models/contour_fast/runtime.py",
      "models/contour_fast/scan.cpp",*[f"models/contour/{m}.py" for m in
      ("__init__","axis","evidence","features","forest","fusion","readout","tabular","transverse")])


def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def output(p,b):
    assert p.resolve()==p and (p.is_relative_to(BASE) or p.parent==OUT)
    if p.exists(): assert p.read_bytes()==b,p
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("xb") as f: f.write(b)


def payload():
    files={s:(ROOT/s).read_bytes() for s in CODE}
    files.update({"check.py":(HERE/"package_check.py").read_bytes(),"README.md":(HERE/"portable_readme.md").read_bytes(),
                  "environment.json":encode(dict(python=sys.version.split()[0],libraries={name:version(name)
                   for name in ("torch","torchvision","ultralytics","scipy","numpy","opencv-python","pyyaml")}))})
    for ds in ("neu","gc10"):
        for s in (42,43,44):
            name=f"{ds}_s{s}_best"
            rec=json.loads((OUT/(name+".json")).read_text("utf-8"))
            folder=RUNS/"contour_packages"/name
            data=(folder/"manifest.json").read_bytes()
            assert rec["exact"] and sha(data)==rec["manifest"]
            meta=json.loads(data)
            assert meta["dataset"]==ds and meta["seed"]==s and meta["role"]=="best"
            assert set(meta["files"])=={"detector.npz","axis.npz","trees.npz"}
            files[f"runs/contour_packages/{name}/manifest.json"]=data
            for key,expected in meta["files"].items():
                content=(folder/key).read_bytes()
                assert sha(content)==expected
                files[f"runs/contour_packages/{name}/{key}"]=content
    assert not any(k.startswith("data/") or Path(k).suffix not in (".npz",".json",".py",".md",".cpp") for k in files)
    for k,v in files.items():
        if not k.endswith(".npz"):
            assert b"C:\\Users\\" not in v and b"C:/Users/" not in v and b"15855" not in v
    files["SHA256.json"]=encode({n:sha(b) for n,b in files.items()})
    return files


def pack():
    files=payload()
    BASE.mkdir(parents=True,exist_ok=True)
    if not ZIP.exists():
        with zipfile.ZipFile(ZIP,"x",allowZip64=True) as z:
            for name,data in sorted(files.items()):
                entry=zipfile.ZipInfo("steel_inference/"+name,(2026,12,23,0,0,0))
                entry.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(entry,data)
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None and z.namelist()==["steel_inference/"+k for k in sorted(files)]
        for name,original in files.items():
            data=z.read("steel_inference/"+name)
            assert data==original
            output(DIR/name,data)
    print(ZIP,len(files),ZIP.stat().st_size,sha(ZIP.read_bytes()),flush=True)


def check():
    assert ZIP.exists()
    pack()
    r=subprocess.run([sys.executable,"-B","-I","check.py"],cwd=DIR,check=True,capture_output=True)
    lines=r.stdout.decode("utf8",errors="replace").splitlines()
    successful=[s for s in lines if s.endswith("CPU OK")]
    assert successful==[f"{ds}_s{s}_best CPU OK" for ds in ("neu","gc10") for s in (42,43,44)]
    output(OUT/"portable.json",encode(dict(archive=ZIP.relative_to(ROOT).as_posix(),sha256=sha(ZIP.read_bytes()),
       bytes=ZIP.stat().st_size,models=successful,isolated=True,interpreter_bundled=False,source=sha(Path(__file__).read_bytes()),
       index=sha((DIR/"SHA256.json").read_bytes()))))
    print("\n".join(lines),flush=True)


if __name__=="__main__":
    assert Path.cwd()==ROOT and sys.dont_write_bytecode and __debug__
    if sys.argv[1:]==["pack"]: pack()
    elif sys.argv[1:]==["check"]: check()
    else: raise SystemExit("pack/check")
