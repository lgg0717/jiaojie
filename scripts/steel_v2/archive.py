"""Archive the completed V2 deliverables without raw data or incomplete training outputs."""
from pathlib import Path
import hashlib,json,zipfile,sys
ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'runs/steel_v2'
ZIP=DEST/'release_v2.zip'
INDEX=ROOT/'reports/steel_v2/release_v2.json'

def sha(data):return hashlib.sha256(data).hexdigest()
def files():
    out=[]
    for folder in ('models/steel_v2','scripts/steel_v2','reports/steel_v2'):
        out.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('release_v2.json',))
    for folder in ('runs/steel_v2/bundles','runs/steel_v2/kernels'):
        if (ROOT/folder).exists():out.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
    for rel in ('configs/steel.yaml','configs/transfer.yaml','models/peer/network.py','models/steel.py','models/regression.py','models/section/filters.py','models/subspace/operators.py','models/contour/forest.py','models/contour_runtime.py'):
        p=ROOT/rel
        if p.is_file():out.append(p)
    return sorted(set(out))
def create():
    assert not ZIP.exists() and not INDEX.exists()
    fs=files(); rec={}
    with zipfile.ZipFile(ZIP,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in fs:
            rel=p.relative_to(ROOT).as_posix(); data=p.read_bytes(); rec[rel]=sha(data)
            z.writestr(rel,data,compress_type=zipfile.ZIP_STORED if p.suffix in {'.npz','.dll','.so','.zip'} else zipfile.ZIP_DEFLATED)
        z.writestr('sha256.json',json.dumps(rec,ensure_ascii=False,sort_keys=True,indent=2))
    INDEX.write_text(json.dumps(dict(bundle=ZIP.relative_to(ROOT).as_posix(),bytes=ZIP.stat().st_size,sha256=sha(ZIP.read_bytes()),items=len(rec),scope='V2 source, GC10 flat numeric bundles, reports and deployment kernels. No raw data, incomplete rare training, interpreter or test set.',files=rec),ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf8')
    print(ZIP,ZIP.stat().st_size,sha(ZIP.read_bytes()),len(rec))
def verify():
    r=json.loads(INDEX.read_text('utf8')); assert r['sha256']==sha(ZIP.read_bytes()) and r['bytes']==ZIP.stat().st_size
    with zipfile.ZipFile(ZIP) as z:
        a=json.loads(z.read('sha256.json')); assert a==r['files'] and len(z.namelist())==len(a)+1
        for rel,h in a.items(): assert sha(z.read(rel))==h and sha((ROOT/rel).read_bytes())==h
if __name__=='__main__':
    if sys.argv[1:] == ['save']:create()
    elif sys.argv[1:] == ['verify']:verify();print('verified')
    else:raise SystemExit(2)

