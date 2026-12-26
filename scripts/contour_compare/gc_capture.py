"""Supply only the required in-memory cache version for GC10 when disk cache writes are suppressed."""
from scripts.contour_compare import snapshot as src
from scripts.contour_compare.snapshot import ROOT,RUNS,OUT,SEEDS,ROLES,Path,sys,torch,timestamp,digest,signed,read_json,put
from ultralytics.data import dataset
from unittest.mock import patch
import json

FIX=OUT/"gc_cache_compat.json"
FIRST=RUNS/"contour_gc_first_cache_failure_0527"
original=dataset.YOLODataset.cache_labels


def inputs():
    return signed([Path(__file__),Path(src.__file__),Path(dataset.__file__),
        ROOT/".venv/Lib/site-packages/ultralytics/data/utils.py",src.lockfile("gc10","r0"),
        RUNS/"contour_full_gc10_input.log",RUNS/"contour_full_gc10_input.err"])


def in_memory_version(self,path):
    assert Path(path).resolve()==ROOT/"data/gc10/labels/valid.cache"
    result=original(self,path)
    # save_dataset_cache_file normally mutates this single key before writing the cache.
    result.setdefault("version",dataset.DATASET_CACHE_VERSION)
    assert result["version"]==dataset.DATASET_CACHE_VERSION
    return result


def signature():
    assert FIRST.is_dir() and not any(FIRST.iterdir()) and read_json(FIX)["files"]==inputs()
    assert not (ROOT/"data/gc10/labels/valid.cache").exists()


def capture(model,verify):
    signature()
    lock=src.lockfile("gc10",model)
    assert src.gc.split("valid")[1]==read_json(src.gc.REF)["splits"]["valid"]
    assert read_json(lock)["files"]==src.sources("gc10",model)
    rows={}
    with patch.object(dataset.YOLODataset,"cache_labels",in_memory_version):
        for s in SEEDS:
            for role in ROLES:
                if not verify: src.capture("gc10",model,s,role)
                r,a,x=src.observed("gc10",model,s,role)
                folder=src.STORE/r["name"]/role
                z=read_json(folder/"metrics.json")
                assert z==json.loads(json.dumps(src.summarize(r),allow_nan=False))
                rows[f"{s}_{role}"]=digest(folder/"audit.json")
                print(timestamp(),r["name"],role,a["epoch"],a["weight"],flush=True)
    signature()
    put(OUT/f"gc10_{model}_capture.json",dict(cache_adapter=digest(FIX),source=digest(lock),checks=rows,version=dataset.DATASET_CACHE_VERSION))


if __name__=="__main__":
    assert __debug__ and Path.cwd()==ROOT and sys.dont_write_bytecode
    torch.set_num_threads(2)
    if sys.argv[1:]==["lock"]:
        assert not FIX.exists() and not any((src.STORE/src.name("gc10","r0",s)/role).exists() for s in SEEDS for role in ROLES)
        assert "KeyError: 'version'" in (RUNS/"contour_full_gc10_input.err").read_text("utf8")
        put(FIX,dict(created=timestamp(),files=inputs(),failure_before_inference=True,cache_writes=False,
             version=dataset.DATASET_CACHE_VERSION,change="restore only the normal cache version key in memory"))
        signature()
        print(digest(FIX),flush=True)
    else:
        assert sys.argv[1] in ("capture","verify") and sys.argv[2] in ("r0","flat")
        capture(sys.argv[2],sys.argv[1]=="verify")
