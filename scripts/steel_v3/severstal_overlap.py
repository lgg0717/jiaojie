"""Audit exact and scaled similarities, never load predictions or fit any detector."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from scripts.steel_v3.severstal_source import ROOT,P,Q,write,sha
from pathlib import Path
import json,cv2,numpy as np,hashlib,functools
VIEWS=(None,0,384,768,1088)
def read(p):return json.loads(p.read_text('utf8'))
def gray(path):
    a=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    assert a.ndim==2
    return a
def desc(a,x,w):
    tile=a if x is None else a[:,x:x+512]
    z=cv2.resize(tile,(w,w//2),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    z-=z.mean()
    return z/max(1.e-9,float(np.linalg.norm(z)))
def rel(p):return p.relative_to(ROOT).as_posix()
@functools.lru_cache(128)
def fine(p,x):return desc(gray(p),x,128)
def compare(X,xp,view,Y,yp,same=False):
    peaks=[];above=0;checks=0;confirmed=[];record=(-2,None,None);n=len(xp)
    assert len(X)==n and len(Y)==len(yp)
    for i in range(0,n,128):
        sim=X[i:i+128]@Y.T
        if same:
            sim[np.arange(len(sim))[:,None]+i>=np.arange(n)]=-2
        checks+=int((sim>-2).sum())
        peaks.extend(sim.max(1).tolist())
        t,j=np.unravel_index(sim.argmax(),sim.shape)
        if sim[t,j]>record[0]:record=(float(sim[t,j]),i+int(t),int(j))
        for u,v in np.argwhere(sim>=.95):
            above+=1
            l=xp[i+int(u)];r=yp[int(v)]
            val=float(fine(l,view)@fine(r,None))
            if val>=.95:
                confirmed.append(dict(query=rel(l),reference=rel(r),coarse=float(sim[u,v]),fine=val))
    v,l,r=record
    assert v<=1.00002 and checks==(n*(n-1)//2 if same else len(X)*len(Y))
    return dict(queries=n,references=len(yp),pairs=checks,coarse_flagged=above,
        flagged=len(confirmed),confirmed=confirmed,
        peak=dict(coarse=v,query=rel(xp[l]),reference=rel(yp[r]),fine=float(fine(xp[l],view)@fine(yp[r],None))))
def main():
    cv2.setNumThreads(1)
    prov=read(Q/'provenance.json');assert sha(P/'manifest.json')==prov['manifest']
    rows=read(P/'manifest.json')['files']
    xp=[P/'images'/f['name'] for f in rows]
    X=np.empty((5,len(xp),512),np.float32)
    for i,(row,path) in enumerate(zip(rows,xp,strict=True)):
        assert sha(path)==row['image_sha256']
        img=gray(path)
        assert img.shape==(256,1600)
        for j,x in enumerate(VIEWS):X[j,i]=desc(img,x,32)
    out={};z={'external_descriptors':int((np.linalg.norm(X,axis=-1)==0).sum())}
    for ds,split,n in [('neu','val',1440),('gc10','valid',2070)]:
        src=ROOT/'data'/ds/'images'
        yp=sorted((src/'train').glob('*.jpg'))+sorted((src/split).glob('*.jpg'))
        assert len(yp)==n
        y=np.empty((n,512),np.float32);h=hashlib.sha256()
        for i,p in enumerate(yp):
            h.update((rel(p)+' '+sha(p)+'\n').encode())
            y[i]=desc(gray(p),None,32)
        z[ds]=int((np.linalg.norm(y,axis=-1)==0).sum())
        v=out[ds]=dict(development_archive=h.hexdigest(),views={})
        for i,x in enumerate(VIEWS):
            v['views']['full' if x is None else str(x)]=compare(X[i],xp,x,y,yp)
        print(ds,[(k,round(t['peak']['coarse'],5),t['flagged']) for k,t in v['views'].items()],flush=True)
    pair=compare(X[0],xp,None,X[0],xp,True)
    print('within',pair['pairs'],pair['peak'],pair['flagged'],z)
    write(Q/'overlap.json',dict(by_dataset=out,within_external=pair,zero_variance=z,threshold=.95,script=sha(Path(__file__)),
                    provenance=sha(Q/'provenance.json'),protocol=sha(Q/'重复样本筛查说明.md')))
if __name__=='__main__':main()

