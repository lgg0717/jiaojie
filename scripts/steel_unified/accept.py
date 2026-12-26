"""One real validation image per dataset through each isolated shipping model, plus CLI smoke and gallery link checks."""
from scripts.steel_v2 import common as C
from scripts.steel_unified import release as Z
import sys,subprocess,os,json
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote
import numpy as np
class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.targets=0
    def handle_starttag(self,tag,attrs):
        if tag=="image":self.links.append(unquote(dict(attrs)["href"]))
        if tag=="rect" and dict(attrs).get("class")=="gt":self.targets+=1

def cli():
    env={**os.environ,"YOLO_CONFIG_DIR":str(Z.DIR/"runs/.ultralytics")}
    mode=C.load(Z.OUT/"deploy/decision.json")["chosen"]
    files=[];stats=[]
    for d,part in (("neu","val"),("gc10","valid")):
        for s in C.SEEDS:
            fp=Z.RUN/f"deploy/{d}/{mode}/s{s}.json.gz"
            r=C.readgz(fp)
            frame=next(f for f in r["frames"] if max(f["scores"],default=0)>=.25)
            assert Path(frame["name"]).name==frame["name"]
            image=C.ROOT/f"data/{d}/images/{part}"/frame["name"]
            assert image.resolve()==image
            dest=Z.RUN/"smoke"/f"{d}_s{s}"
            cmd=[sys.executable,"-I","-B","-c","import sys,runpy;sys.path.insert(0,'.');runpy.run_module('scripts.steel_unified.infer',run_name='__main__')",
                 d,str(image),"--seed",str(s),"--fast"]
            if not dest.exists():cmd+=["--out",str(dest)]
            v=subprocess.run(cmd,cwd=Z.DIR,env=env,capture_output=True,encoding="utf8",errors="replace")
            if v.returncode:raise RuntimeError(v.stdout+v.stderr)
            obj=json.loads(v.stdout[v.stdout.index('{\n  "image"'):])
            assert obj==C.load(dest/"detections.json")
            assert (dest/"preview.png").read_bytes().startswith(b"\x89PNG")
            rows=np.array([[*q["xyxy"],q["score"],q["class_id"]] for q in obj["detections"]],np.float32).reshape(-1,6)
            raw=np.column_stack([frame["boxes"],frame["scores"],frame["classes"]]).astype(np.float32)
            keep=raw[raw[:,4]>=.25].copy()
            l,t,right,b=C.WINDOW[d]
            h,w=C.RAW[d]
            keep[:,:4]=(keep[:,:4]-[l,t,l,t])*[w/(right-l),h/(b-t),w/(right-l),h/(b-t)]
            keep[:,:4]=np.clip(keep[:,:4],0,[w,h,w,h])
            keep=keep[(keep[:,2]>keep[:,0])&(keep[:,3]>keep[:,1])]
            np.testing.assert_array_equal(keep,rows)
            files.extend([image,fp,dest/"detections.json",dest/"preview.png"])
            stats.append(dict(dataset=d,seed=s,image=frame["name"],rows=len(rows),exact=True))
            print(d,s,len(rows),"CLI exact",flush=True)
    page=Z.OUT/"非焊缝复核.html"
    parser=Check()
    parser.feed(page.read_text("utf8"))
    assert len(parser.links)==parser.targets==23
    for link in parser.links:
        p=(page.parent/link).resolve()
        assert p.parent==C.ROOT/"data/gc10/images/valid" and p.is_file()
        files.append(p)
    C.save(Z.OUT/"acceptance.json",dict(archive=C.sha(Z.FILE),isolated=True,real_frames=stats,
            gallery_links=len(parser.links),files=C.hashes([page,*files,Path(__file__)])))
if __name__=="__main__":C.guard();cli()
