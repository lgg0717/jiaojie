"""Single-GPU sequential execution. No selection on scores. Run again only after checking any interruption."""
from .base import *
import sys, subprocess, shutil
from datetime import datetime


def main():
    check()
    logs=WORK/"logs"
    logs.mkdir(exist_ok=True)
    for job in JOBS:
        if done(*job).exists():
            finished(*job)
            continue
        assert shutil.disk_usage(ROOT).free>4*1024**3
        path=logs/(key(*job)+"_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".log")
        print("START",C.stamp(),path.name,flush=True)
        with path.open("xb") as out:
            result=subprocess.run([sys.executable,"-B","-u","-m","scripts.steel_v3.horizontal.run",*map(str,job)],
                                  stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING="utf-8"))
        if result.returncode:
            print(path.read_text("utf8",errors="replace")[-2000:],flush=True)
            raise SystemExit(result.returncode)
        print("OK",C.stamp(),finished(*job),flush=True)
    print("All 18 runs verified",flush=True)


if __name__=="__main__":
    main()
