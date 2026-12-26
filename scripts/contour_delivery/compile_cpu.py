"""Compile an optional acceleration library locally, without changing the Python environment."""
from models.contour_fast.native import ROOT,CPP,LIB,FLAGS,LINK,dest,sha,files,Kernel
from pathlib import Path
from datetime import datetime
import os,sys,subprocess,json,shutil


def main():
    assert sys.dont_write_bytecode and __debug__ and Path.cwd()==ROOT
    d=dest()
    if not (d/"build.json").exists():
        default=Path("C:/msys64/ucrt64/bin/g++.exe")
        compiler=default if default.is_file() else Path(shutil.which("g++") or "")
        if not compiler.is_file(): raise FileNotFoundError("A local x64 g++ compiler is needed only for this optional path")
        d.mkdir(parents=True,exist_ok=False)
        env={**os.environ,"PATH":str(compiler.parent)+os.pathsep+os.environ.get("PATH","")}
        version=subprocess.check_output([str(compiler),"--version"],env=env,text=True).splitlines()[0]
        subprocess.run([str(compiler),*FLAGS,*LINK,str(CPP),"-o",str(d/LIB)],env=env,check=True,cwd=d)
        info=dict(compiler=str(compiler),version=version,compiler_sha256=sha(compiler),flags=list(FLAGS+LINK),
           source=sha(CPP),file=sha(d/LIB),created=datetime.now().astimezone().isoformat(timespec="seconds"))
        with (d/"build.json").open("x",encoding="utf8") as f: json.dump(info,f,ensure_ascii=False,indent=2)
    Kernel()
    print(files(),files().stat().st_size,sha(files()),flush=True)


if __name__=="__main__": main()
