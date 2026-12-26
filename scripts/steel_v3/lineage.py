"""Reconstruct superseded versions byte for byte to preserve original locks without changing them."""
from scripts.steel_v2 import common as C
from pathlib import Path
from hashlib import sha256
OUT=C.ROOT/"reports/steel_v3"
CODE=C.ROOT/"scripts/steel_v3"
VAULT=CODE/"signed_versions"

def old(variant):
    p=CODE/"speed_limit.py"
    a=p.read_text("utf8")
    a=a.replace("speed_limit9","speed_limit"+(str(variant) if variant>1 else ""))
    if variant<=8:a=a.replace("rows[rows[:,4]>.001].copy()","rows[rows[:,4]>=.25].copy()")
    if variant<=7:a=a.replace('if m.variant=="unified":\n            m.post.replay()\n            m.tiny.copy_', 'if m.variant=="unified":m.tiny.copy_')
    if variant<=6:a=a.replace("m.kernel.","m.fast.")
    if variant<=5:
        a=a.replace("from models.steel_v3 import engine as E\n","")
        a=a.replace("raw=m.forward(x)","raw=m.decode(x)")
        a=a.replace('if m.variant=="unified":m.tiny.copy_', 'm.tiny.copy_')
        a=a.replace('m=E.Engine(E.BUNDLES/"base"/f"{ds}_s{s}","unified","cuda:0","fp16","original",True,True,True)',
                    'm=U.Detector(C.R/"steel_unified/bundles"/f"{ds}_s{s}","cuda:0",mode="spatial_mixed",graph=True,accelerated=True)')
    if variant<=4:a=a.replace("return rows[rows[:,4]>=.25].copy()","return V.original(rows,m.ds,.25)")
    if variant<=3:a=a.replace("return V.original(rows,m.ds,.25)","return m.original(rows,.25)")
    if variant<=2:a=a.replace("@torch.inference_mode()\n","")
    if variant==1:a=a.replace("ref=R.S.check_reference","ref=ST.S.check_reference")
    return p,a.encode()
def freeze(directory,p,raw):
    lock=OUT/directory/"lock.json"
    doc=C.load(lock)
    key=p.relative_to(C.ROOT).as_posix()
    expected=doc["files"][key]
    assert sha256(raw).hexdigest()==expected,(directory,expected,sha256(raw).hexdigest())
    name=VAULT/(p.stem+"_"+expected[:12]+".py.txt")
    if not name.exists():
        name.parent.mkdir(parents=True,exist_ok=True)
        with name.open("xb") as f:f.write(raw)
    assert C.sha(name)==expected
    C.check({k:v for k,v in doc["files"].items() if k!=key})
    return dict(lock=lock,lock_sha256=C.sha(lock),original=key,archive=name,sha256=expected,current_path_matches=C.sha(p)==expected)
def run():
    C.guard()
    result=[]
    p=CODE/"device_accuracy.py"
    for ds in ("neu","gc10"):
        raw=p.read_bytes()
        if ds=="neu":raw=raw.replace(b'if ds=="gc10" and version=="paired":',b'if ds=="gc10":')
        result.append(freeze("devices/base/"+ds,p,raw))
    for variant in range(1,10):
        name="speed_limit"+(str(variant) if variant>1 else "")
        result.append(freeze(name+"/neu",*old(variant)))
    result.append(freeze("speed_limit9/gc10",*old(9)))
    C.save(OUT/"signed_versions.json",dict(versions=result,script=C.sha(Path(__file__)),original_records_changed=False))
    print(len(result),"signed versions recovered")
if __name__=="__main__":run()
