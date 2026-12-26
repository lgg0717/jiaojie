"""Provenance audit only. Never load third-party code, weights, or competition test images."""
import collections, csv, hashlib, io, json, re, sys, zipfile, time, requests, zlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/"runs/steel_v3/external/severstal_v1"
Q=ROOT/"reports/steel_v3/independent"
REV="65ba215610355a087673967cba9b36c48cad0aad"
LINK=f"https://huggingface.co/datasets/rohanath/severstal-steel-detection/resolve/{REV}/Severstal%20Steel%20Defect%20Detection.zip?download=true"
HS="89daa2016d3990f60e45980a795ef1cafa010613374ada0c8588e270d9656872"
Z=P.parent/"severstal-65ba215.zip"
SIZE=2568669047
TOP='severstal-steel-defect-detection/'
def stamp():return datetime.now(timezone.utc).isoformat()
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def write(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(o,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if not p.exists():
        with p.open("xb") as w:w.write(b)
    assert p.read_bytes()==b,p

def fetch():
    for trial in range(18):
        pos=Z.stat().st_size if Z.is_file() else 0
        if pos==SIZE:break
        assert pos<SIZE
        try:
            with requests.get(LINK,stream=True,timeout=(20,90),headers={"Range":f"bytes={pos}-{SIZE-1}","Accept-Encoding":"identity"}) as r:
                r.raise_for_status()
                assert (r.status_code==206 and r.headers['content-range']==f'bytes {pos}-{SIZE-1}/{SIZE}') or (not pos and r.status_code==200)
                assert r.history[0].headers.get('X-Repo-Commit')==REV
                with Z.open('ab' if pos else 'xb') as f:
                    for b in r.iter_content(1024*1024):
                        f.write(b)
                        if f.tell()//(128<<20)!=pos//(128<<20):print(stamp(),f.tell(),flush=True)
                        pos=f.tell()
        except requests.RequestException as e:
            print(stamp(),trial,type(e).__name__,pos,flush=True)
            time.sleep(3)
    assert Z.stat().st_size==SIZE and sha(Z)==HS
    write(Q/'archive.json',dict(url=LINK,commit=REV,size=SIZE,sha256=HS,finished_utc=stamp()))
def audit():
    import cv2,numpy as np
    cv2.setNumThreads(1)
    assert sha(Z)==HS
    m=json.loads((P/'manifest.json').read_text())
    rows=m['files']
    assert len(rows)==6666 and len({f['name'] for f in rows})==6666
    covered,clean=set(),set()
    for d,split in [('neu','train'),('neu','val'),('gc10','train'),('gc10','valid')]:
        for p in (ROOT/'data'/d/'images'/split).glob('*.jpg'):
            covered.add(sha(p))
            clean.add(hashlib.sha256(cv2.imread(str(p),0).tobytes()).hexdigest())
    hist=collections.Counter()
    with zipfile.ZipFile(Z) as z:
        names=z.namelist()
        cnt=lambda p,ext:{Path(q).name for q in names if q.startswith(TOP+p) and q.endswith(ext) and not Path(q).name.startswith('.')}
        tns=cnt('train/images/','.jpg')
        assert tns=={r['name'] for r in rows}
        assert cnt('train/labels/','.txt')=={Path(q).stem+'.txt' for q in tns}
        vns=cnt('val/images/','.jpg')
        assert len(vns)==5902 and not vns&tns
        b=z.read(TOP+'train.csv')
        masks=collections.defaultdict(list)
        for name,c,enc in list(csv.reader(io.StringIO(b.decode())))[1:]:
            assert int(c) in range(1,5)
            masks[name.strip()].append((int(c),enc.strip()))
        assert masks.keys()==tns
        seen=set()
        for rec in rows:
            f=rec['name']
            assert re.fullmatch(r'[0-9a-f]{9}\.jpg',f)
            im=(P/'images'/f).read_bytes()
            txt=(P/'labels'/(Path(f).stem+'.txt')).read_bytes()
            assert im==z.read(TOP+'train/images/'+f) and txt==z.read(TOP+'train/labels/'+Path(f).stem+'.txt')
            assert hashlib.sha256(im).hexdigest()==rec['image_sha256'] and rec['image_sha256'] not in covered
            assert hashlib.sha256(txt).hexdigest()==rec['label_sha256']
            frame=cv2.imdecode(np.frombuffer(im,np.uint8),0)
            assert frame.shape==(256,1600)
            h=hashlib.sha256(frame.tobytes()).hexdigest()
            assert h not in clean
            seen.add(h)
            raw=np.array([list(map(float,s.split())) for s in txt.splitlines() if s.strip()])
            assert raw.shape==(rec['gt_count'],5) and np.isfinite(raw).all() and np.all(raw[:,3:]>0)
            half=raw[:,3:]/2
            xy=np.column_stack((raw[:,0],(raw[:,1:3]-half)*[1600,256],(raw[:,1:3]+half)*[1600,256]))
            assert abs(xy-xy.round()).max()<.003
            gt=collections.Counter(map(tuple,xy.round().astype(int)))
            hist['box_duplicates']+=len(raw)-len(gt)
            hist['positive']+=1
            hist['gt']+=len(raw)
            hist['thin_fp32']+=rec['gt_slender']
            hist['thin_integer']+=int((raw[:,3:]*[1600,256]).round().max(1).__ge__((raw[:,3:]*[1600,256]).round().min(1)*4).sum())
            comps=collections.Counter()
            for c,enc in masks[f]:
                mask=np.zeros(1600*256,np.uint8)
                a=np.fromstring(enc,dtype=np.int32,sep=' ').reshape(-1,2)
                start=a[:,0]-1
                end=start+a[:,1]
                assert start.min()>=0 and end.max()<=mask.size and np.all(start[1:]>=end[:-1])
                np.add.at(mask,start,1)
                np.subtract.at(mask,end[end<len(mask)],1)
                mask=mask.cumsum(dtype=np.uint8).reshape(1600,256).T.copy()
                assert mask.sum()==a[:,1].sum()
                n,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
                for x,y,w,h,u in stats[1:]:
                    comps[(c,x,y,x+w,y+h)]+=1
            hist['components']+=sum(comps.values())
            hist['exact_component_boxes']+=sum((gt&comps).values())
            hist['exact_frames']+=int(gt==comps)
            hist['class_disagreement_frames']+=int({g[0] for g in gt}!={g[0] for g in comps})
            for k,v in gt.items():hist['boxes_class_'+str(k[0])]+=v
            if hist['positive']%1000==0:print('verified',hist['positive'],flush=True)
    hist['unique_grayscale']=len(seen)
    write(Q/'provenance.json',dict(sha256=HS,commit=REV,metadata_sha=hashlib.sha256(b).hexdigest(),
           manifest=sha(P/'manifest.json'),code=sha(Path(__file__)),observations=hist,
           validation_folder_images=len(vns),development_overlap_bytes=0,development_overlap_gray=0,
           selected_folder='train',selection_by_csv='identical to all positive IDs in train.csv'))
    print(hist)
if __name__=='__main__':
    if sys.argv[1]=='fetch' and not (Q/'archive.json').exists():fetch()
    audit()

