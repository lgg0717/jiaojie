"""Build optional local inference kernels. No package install or modifications to the environment."""
from models.steel_v2.native import FLAGS,dest,SOURCE,LIB,sha,Kernel
import shutil,os,subprocess,json
from pathlib import Path
def build():
    out=dest()
    if not (out/"build.json").is_file():
        compiler=Path("C:/msys64/ucrt64/bin/g++.exe")
        if not compiler.is_file():compiler=Path(shutil.which("g++") or "")
        if not compiler.is_file():raise FileNotFoundError("Install a local g++ to build optional native inference")
        env={**os.environ,"PATH":str(compiler.parent)+os.pathsep+os.environ.get("PATH","")}
        out.mkdir(parents=True,exist_ok=True)
        if (out/LIB).exists():raise FileExistsError("Incomplete earlier build at "+str(out))
        version=subprocess.check_output([str(compiler),"--version"],text=True,env=env).splitlines()[0]
        subprocess.run([str(compiler),*FLAGS,str(SOURCE),"-o",str(out/LIB)],cwd=out,env=env,check=True)
        with (out/"build.json").open("x",encoding="utf8") as f:
            json.dump(dict(compiler=version,source=sha(SOURCE),file=sha(out/LIB),flags=list(FLAGS)),f,indent=2)
    Kernel()
    print(out,sha(out/LIB))

if __name__=="__main__":build()
