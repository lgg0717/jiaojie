"""Local milestone archive. Verification never writes back into the checked tree."""
import hashlib, json, sys, zipfile
from datetime import datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "runs/frozen_contour_v1"
INDEX = ROOT / "reports/frozen_contour_v1.json"
BUNDLE = DEST / "steel_v1.zip"
PORTABLE = "runs/contour_release/steel_inference.zip"
RELEASE_SHA = "6dc1080e094a0dc883f0b2c746787f7f4060abddd818b3c9c6655ed6ecd57afc"
def sha(data):
    return hashlib.sha256(data).hexdigest()
def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def paths():
    for p in ["README.md","AGENTS.md","本轮结果.md",".gitignore",PORTABLE]:
        yield ROOT / p
    for folder in ["models","scripts","configs","docs","reports",
                   "runs/contour_packages","runs/contour_fit","runs/contour_gc_fit",
                   "runs/contour_priors","runs/contour_gc_priors",
                   "runs/contour_source","runs/contour_compare_source","runs/contour_gallery",
                   "runs/contour_constant"]:
        for p in (ROOT/folder).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                yield p
    for pattern in ["contour_neu_*_s4?","contour_gc10_*_s4?","xr_neu_flat_s4?",
                    "neu_r0_s4?","gc10_r0_s4?","flat_gc10_recovery_s4?"]:
        for d in (ROOT/"runs").glob(pattern):
            for p in d.iterdir():
                if p.is_file():
                    yield p
                elif p.name in {"best","last","weights","validation","last_validation","assignment","coverage"}:
                    yield from (q for q in p.rglob("*") if q.is_file())
def create():
    assert not INDEX.exists() and not BUNDLE.exists()
    assert checksum(ROOT/PORTABLE)==RELEASE_SHA
    candidates=sorted(set(paths()))
    DEST.mkdir(exist_ok=True)
    files={}
    with zipfile.ZipFile(BUNDLE,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in candidates:
            name=p.relative_to(ROOT).as_posix()
            assert p.resolve().is_relative_to(ROOT) and not p.is_symlink()
            data=p.read_bytes()
            files[name]=sha(data)
            z.writestr(name,data,compress_type=zipfile.ZIP_STORED if p.suffix in {".gz",".npz",".zip",".jpg",".png"} else zipfile.ZIP_DEFLATED)
        z.writestr("sha256.json",json.dumps(files,indent=2,ensure_ascii=False,sort_keys=True))
    with INDEX.open("x",encoding="utf8") as f:
        json.dump(dict(created=datetime.now().astimezone().isoformat(),bundle=BUNDLE.relative_to(ROOT).as_posix(),
            bytes=BUNDLE.stat().st_size,sha256=checksum(BUNDLE),items=len(files),inference=PORTABLE,
            inference_sha256=RELEASE_SHA,scope="V1 detector best and last, R0, predictions, calibration, deployment, code and reports. No raw dataset, caches, or interpreter.",files=files),f,ensure_ascii=False,indent=2)
def verify():
    record=json.loads(INDEX.read_text("utf8"))
    assert record["sha256"]==checksum(BUNDLE) and record["bytes"]==BUNDLE.stat().st_size
    with zipfile.ZipFile(BUNDLE) as z:
        index=json.loads(z.read("sha256.json"))
        assert record["files"]==index and len(z.namelist())==len(index)+1
        assert index[PORTABLE]==RELEASE_SHA and record["items"]==len(index)
        for p,s in index.items():
            assert sha(z.read(p))==s==checksum(ROOT/p),p
    print("verified",len(index),record["bytes"],record["sha256"])
if __name__=="__main__":
    assert __debug__ and Path.cwd()==ROOT and sys.argv[1:] in [["save"],["verify"]]
    if sys.argv[1]=="save":create()
    verify()
