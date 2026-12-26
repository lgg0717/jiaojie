"""Write-once local research snapshot, separate from the portable inference ZIP and prior versions."""
from scripts.steel_v2 import common as C
from pathlib import Path
import zipfile,hashlib,sys
RUN=C.R/"steel_unified"
OUT=C.ROOT/"reports/steel_unified"
DEST=RUN/"unified_research.zip"
INDEX=OUT/"research_archive.json"
def payload():
    paths={C.ROOT/"reports/统一版结果.md",RUN/"steel_unified.zip"}
    for folder in (C.ROOT/"models/steel_unified",C.ROOT/"scripts/steel_unified",OUT,RUN/"bundles",
                   RUN/"neu",RUN/"gc10",RUN/"deploy"):
        paths.update(p for p in folder.rglob("*") if p.is_file() and p!=INDEX and "__pycache__" not in p.parts)
    for f in (OUT/"study_lock.json",OUT/"deploy_lock.json",OUT/"controls_lock.json",OUT/"train_lock.json"):
        C.check(C.load(f)["files"])
        for k in C.load(f)["files"]:
            q=C.ROOT/k
            if k.startswith(("models/","scripts/","configs/")) and q.suffix in (".py",".cpp",".cu",".yaml"):
                paths.add(q)
    for d in C.NAMES:
        for role in ("best","last"):
            for k in (C.OUT/f"study/flat/{d}/{role}.json",C.RUN/f"study/flat/{d}/{role}/curves.npz"):paths.add(k)
        paths.update((C.OUT/f"deploy/flat/{d}/summary.json",C.RUN/f"deploy/flat/{d}/curves.npz"))
    for f in (OUT/"acceptance.json",OUT/"audit.json",OUT/"gallery.json",OUT/"deploy/decision.json"):
        C.check(C.load(f)["files"])
    assert all(p.resolve()==p and p.is_relative_to(C.ROOT) and p.suffix not in (".dll",".exe",".pt",".jpg",".png") for p in paths)
    return sorted(paths)
def run(create):
    if create:
        assert not INDEX.exists() and not DEST.exists()
        paths=payload()
        info=C.hashes(paths)
        with zipfile.ZipFile(DEST,"x") as z:
            for k in sorted(info):
                src=C.ROOT/k
                kind=zipfile.ZIP_STORED if src.suffix in (".gz",".npz",".zip") else zipfile.ZIP_DEFLATED
                z.writestr(zipfile.ZipInfo(k),src.read_bytes(),compress_type=kind)
            z.writestr("SHA256.json",C.dumps(info).encode())
        C.save(INDEX,dict(file=DEST,sha256=C.sha(DEST),size=DEST.stat().st_size,files=info,items=len(info),
              scope="Research evidence and numerical inference package. Requires project dependencies, signed upstream training files and local data for full reproduction. No raw images or interpreter."))
    a=C.load(INDEX)
    assert a["sha256"]==C.sha(DEST) and a["size"]==DEST.stat().st_size
    C.check(a["files"])
    with zipfile.ZipFile(DEST) as z:
        assert z.namelist()==sorted(a["files"])+["SHA256.json"]
        assert z.read("SHA256.json")==C.dumps(a["files"]).encode()
        for k,h in a["files"].items():assert hashlib.sha256(z.read(k)).hexdigest()==h
    print("Verified U1 research snapshot",a["items"],a["size"],a["sha256"],flush=True)
if __name__=="__main__":
    C.guard()
    assert sys.argv[1:] in (["save"],["verify"])
    run(sys.argv[1]=="save")
