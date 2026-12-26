"""Source-independent image grouping. Uses no predictions, no model, no split changes."""
from scripts.steel_v3.severstal_overlap import gray,cv2,P,Q,ROOT,read,sha,write
from scripts.steel_v3.severstal_summary import table,relative
from scripts.steel_v3.severstal_masks import BOX
from pathlib import Path
from scipy.spatial import cKDTree
from functools import lru_cache
from collections import Counter
import math, numpy as np
PROT=Q/'近重复与抽样单元.md'
NPIX=1600*256
@lru_cache(maxsize=120)
def image(name):
    data=gray(P/'images'/name)
    assert data.dtype==np.uint8 and data.shape==(256,1600)
    return data
def build():
    cv2.setNumThreads(1)
    assert sha(P/'manifest.json')==read(Q/'provenance.json')['manifest']
    r=read(P/'manifest.json')['files']
    names=[t['name'] for t in r]
    assert len(names)==len(set(names))==6666 and sorted(names)==names
    f=np.empty((len(names),128),np.float64)
    for i,item in enumerate(r):
        assert sha(P/'images'/item['name'])==item['image_sha256']
        a=image(item['name'])
        f[i]=a.reshape(8,32,16,100).mean((1,3),dtype=np.float64).ravel()
    pairs=sorted(cKDTree(f).query_pairs(2.*math.sqrt(f.shape[1])+1.e-8,eps=0.0))
    print('blocked pairs to verify',len(pairs),flush=True)
    assert sha(BOX)==read(Q/'masks.json')['rle_boxes']
    gt=read(BOX)
    parent=list(range(len(names)))
    def root(j):
        while parent[j]!=j:
            parent[j]=parent[parent[j]];j=parent[j]
        return j
    rows=[]
    for i,j in pairs:
        a,b=image(names[i]),image(names[j])
        d=np.subtract(a,b,dtype=np.int16)
        sq=int(np.square(d,dtype=np.int32).sum(dtype=np.int64))
        assert math.isclose(math.sqrt(sq),cv2.norm(a,b,cv2.NORM_L2),abs_tol=1.e-6,rel_tol=1.e-6)
        if sq>4*NPIX:continue
        mx=int(np.abs(d).max())
        assert sq>0 and mx>0
        h,k=gt[names[i]],gt[names[j]]
        rows.append(dict(first=names[i],second=names[j],rmse=math.sqrt(sq/NPIX),max_abs=mx,
            different_pixels=int((d!=0).sum()),boxes_first=len(h),boxes_second=len(k),
            equal_box_set=h==k,equal_count=len(h)==len(k)))
        u,v=sorted([root(i),root(j)]);parent[v]=u
    assert any(r['first']=='caf49d870.jpg' and r['second']=='ef5c1b08e.jpg' for r in rows)
    roots=[root(i) for i in range(len(names))]
    ix={v:k for k,v in enumerate(sorted(set(roots)))}
    members=[ix[j] for j in roots]
    sizes=Counter(members)
    level=[dict(name=t,group=u,leader=names[roots[i]],size=sizes[u]) for i,(t,u) in enumerate(zip(names,members,strict=True))]
    table(Q/'near_pairs.csv',rows);table(Q/'near_groups.csv',level)
    summary=dict(images=len(names),examined=len(names)*(len(names)-1)//2,checked_exactly=len(pairs),
        edges=len(rows),pointwise_le2=sum(x['max_abs']<=2 for x in rows),
        different_annotation=sum(not x['equal_box_set'] for x in rows),different_count=sum(not x['equal_count'] for x in rows),
        groups=len(ix),maximum_size=max(sizes.values()),grouped_images=sum(t>1 for t in sizes.values())+len(names)-len(ix),
        nontrivial=sum(t>1 for t in sizes.values()),histogram=dict(sorted(Counter(sizes.values()).items())))
    assert summary['grouped_images']==sum(t for t in sizes.values() if t>1)
    data=dict(summary=summary,group=members,files={relative(q):sha(q) for q in
        (Path(__file__),PROT,Q/'near_groups.csv',Q/'near_pairs.csv',Q/'provenance.json',BOX,P/'manifest.json',Path(__file__).with_name('severstal_overlap.py'))})
    write(Q/'near.json',data);print(summary,flush=True)
if __name__=='__main__':build()

