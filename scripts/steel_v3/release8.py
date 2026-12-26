"""Build a local offline D3 inference bundle. No datasets or labels."""
from scripts.steel_v2 import common as C
from pathlib import Path
import zipfile,hashlib,json,sys
ROOT=C.ROOT
OUT=ROOT/"runs/steel_v3/release"
ZIP=OUT/"steel_v3_gain_inference_v8.zip"
CODE=["models/__init__.py","models/steel.py","models/section/__init__.py","models/section/filters.py","models/subspace/__init__.py","models/subspace/operators.py","models/peer/__init__.py","models/peer/network.py",
"models/steel_v2/__init__.py","models/contour/__init__.py","models/contour/axis.py","models/contour/features.py","models/contour/forest.py","models/contour/readout.py","models/contour/tabular.py","models/contour/fusion.py","models/contour/transverse.py","models/contour/evidence.py","models/regression.py","models/steel_v2/edges.py","models/steel_v2/priority.py","models/steel_v2/fast.py","models/steel_v2/runtime.py","models/steel_v2/native.py","models/steel_v2/fast.cpp",
"models/steel_v2/compiler.py","models/steel_v2/depth.cu","models/steel_v2/spatial.py",
"models/contour_fast/__init__.py","models/contour_fast/native.py","models/contour_fast/scan.cpp","models/steel_unified/__init__.py","models/steel_unified/runtime.py","models/steel_unified/native.py","models/steel_unified/read.py",
"models/steel_v3/__init__.py","models/steel_v3/gain.py","models/steel_v3/deploy.py",
"scripts/__init__.py","scripts/steel_v3/__init__.py","scripts/steel_v3/bench.py","scripts/steel_v3/predict.py",
"scripts/steel_v3/ops.py","scripts/steel_v2/__init__.py","scripts/steel_v2/common.py"]
def main():
    assert not ZIP.exists()
    files={}
    for q in CODE:
        p=ROOT/q
        if p.is_file():files[q]=p.read_bytes()
    readme=(ROOT/"reports/steel_v3/结果.md").read_bytes()
    files["RESULTS.md"]=readme
    for ds in C.NAMES:
        for s in C.SEEDS:
            base=C.R/"steel_v3/devices/gain"/f"{ds}_s{s}"
            m=C.load(base/"manifest.json")
            assert m["dataset"]==ds and "gain" in m["variants"]
            for q in ("manifest.json","r0.npz","detector.npz","axis.npz","trees.npz","gain.npz"):
                files[f"bundles/gain/{ds}_s{s}/{q}"]=(base/q).read_bytes()
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    files["SHA256.json"]=(C.dumps(hashes)+"\\n").encode()
    OUT.mkdir(parents=True,exist_ok=True)
    with ZIP.open("xb") as f:
        with zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for q in sorted(files):z.writestr(q,files[q])
    C.save(OUT/"manifest_v8.json",dict(format="steel-v3-gain-1",files=hashes,zip=ZIP,sha256=C.sha(ZIP),bytes=ZIP.stat().st_size,
        dataset_only=True,training_only=True,independent_test=False))
    print(ZIP,C.sha(ZIP),ZIP.stat().st_size,len(files),flush=True)
if __name__=="__main__":main()









