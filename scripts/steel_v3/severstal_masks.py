"""RLE connected-component sensitivity on existing scores, no inference."""
from scripts.steel_v3.severstal_replay import *
from scripts.steel_v3.severstal_source import Z,TOP,HS
import cv2, csv, collections, zipfile
BOX=WORK/'rle_boxes.json'
def decode(text):
    runs=np.fromstring(text,dtype=np.int32,sep=' ').reshape(-1,2)
    start=runs[:,0]-1;end=start+runs[:,1]
    assert (runs[:,1]>0).all() and start.min()>=0 and end.max()<=1600*256 and (end[:-1]<=start[1:]).all()
    # Independent expansion to (row,column), with no polygon or area filtering.
    pixels=np.repeat(start-np.r_[0,np.cumsum(runs[:-1,1])],runs[:,1])+np.arange(int(runs[:,1].sum()))
    m=np.zeros((256,1600),np.uint8)
    m[pixels%256,pixels//256]=1
    assert m.sum()==len(pixels)
    n,_,t,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    return [(int(x),int(y),int(x+w),int(y+h)) for x,y,w,h,area in t[1:]]
def build():
    cv2.setNumThreads(1)
    provenance=read(Q/'provenance.json')
    assert sha(Z)==HS==provenance['sha256']
    with zipfile.ZipFile(Z) as z:b=z.read(TOP+'train.csv')
    assert hashlib.sha256(b).hexdigest()==provenance['metadata_sha']
    groups=collections.defaultdict(list)
    ids=set()
    for nam,c,enc in list(csv.reader(io.StringIO(b.decode())))[1:]:
        name=nam.strip();k=int(c)
        assert (name,k) not in ids
        ids.add((name,k))
        for t in decode(enc):groups[name].append([k,*t])
    assert len(groups)==6666
    stats=collections.Counter()
    for f in read(P/'manifest.json')['files']:
        name=f['name']
        g=sorted(groups[name]);groups[name]=g
        ext=collections.Counter(map(tuple,g))
        raw=decode_label(P/'labels'/(name[:-4]+'.txt')).round().astype(int)
        prev=collections.Counter(map(tuple,raw))
        assert not prev-ext
        missed=ext-prev
        stats['missing_frames']+=int(bool(missed))
        stats['missing_boxes']+=sum(missed.values())
        for i,x,y,z,v in g:
            w,h=z-x,v-y
            thin=int(max(w,h)>=4*min(w,h))
            overlap=max(max(0,min(z,b+512)-max(x,b)) for b in [0,384,768,1088])
            stats[f'gt_class_{i}']+=1;stats[f'thin_class_{i}']+=thin
            for sub in ['all']+(['thin'] if thin else []):
                stats[sub]+=1
                stats[sub+'_wider_than_window']+=int(w>512)
                stats[sub+'_contained']+=int(overlap==w)
                for thr in [50,75,95]:
                    stats[f'{sub}_impossible_{thr}']+=int(100*overlap<thr*w)
    assert stats['all']==19958 and stats['missing_boxes']==1463 and stats['missing_frames']==427
    write(BOX,groups)
    write(Q/'masks.json',dict(counts=stats,source=sha(Q/'provenance.json'),rle_boxes=sha(BOX),
             method=sha(Path(__file__)),supplement=sha(Q/'原掩膜复核.md')))
    print(stats,flush=True)
def replay(a,s,groups,w,fn):
    r=load(cache(a,s))
    old=read(Q/'models'/f'{a}_s{s}.json')
    assert old['sha256']==sha(cache(a,s)) and old['draws_sha']==hashlib.sha256(w).hexdigest()
    num=[];status=[];scores=[];op=[];cls=np.zeros((4,4),int)
    for f,t in zip(r['frames'],read(P/'manifest.json')['files'],strict=True):
        assert t['name']==f['name']
        gt=np.asarray(groups[t['name']],np.float32)
        pr=np.asarray(f['pred'],np.float32).reshape(-1,6)
        ov=overlap(gt[:,1:],pr)
        yy=marks(gt,pr,ov)
        thin=membership(gt)
        num.append((len(gt),thin.sum(),len(pr)))
        status.append(yy);scores.append(pr[:,4])
        keep=pr[:,4]>=.25
        hits=yy[0][keep,0];hits=hits[hits>=0]
        tt=(yy[1][keep,0]>=0).sum()
        op.append((keep.sum(),len(hits),tt,thin[hits].sum()))
        k=gt[:,0].astype(int)-1
        for j,v in enumerate([k,k[thin],k[hits],k[hits[thin[hits]]]]):cls[:,j]+=np.bincount(v,minlength=4)
    num=np.asarray(num,np.int32);op=np.array(op,np.int32)
    order=np.argsort(-np.concatenate(scores),kind='stable')
    idx=np.repeat(np.arange(len(num)),num[:,2])[order]
    seq=[np.concatenate(x)[order].T for x in zip(*status)]
    data={};points={};diff=[]
    for k,key in enumerate(KEYS):
        labels=num[:,k%2]
        yy=seq[(0,1,0,2)[k]]
        code=np.where(yy>=0,1,yy).astype('i1')
        mat=fn(w,labels,idx,code,k>=2)
        for j in range(3):
            for t,rr in enumerate(code):
                vals=np.repeat(rr,w[j,idx])
                ref=(original if k<2 else integrate)(vals[vals!=-2]==1,w[j]@labels)
                diff.append(abs(mat[j,t]-ref))
        assert max(diff)<1e-11
        data[key]=100*mat.mean(1)
        points[key]=dict(ap=data[key][0],ap50=100*mat[0,0],ap75=100*mat[0,5],n=int(labels.sum()),by_threshold=(100*mat[0]).tolist())
    n,thin,tot=map(int,num.sum(0))
    det,hits,th,common=map(int,op.sum(0))
    operating=dict(conf=.25,all_hits=hits,thin_hits=th,thin_hits_full_match=common,detections=det,fp=det-hits,
         fp_per_positive_image=(det-hits)/len(num),precision=100*hits/max(det,1),recall=100*hits/n,
         slender_recall=100*th/thin,slender_all_first=100*common/thin)
    tag=f'rle_{a}_s{s}'
    path=WORK/(tag+'.npz')
    data.update(op=op,num=num)
    if path.exists():
        with np.load(path,allow_pickle=False) as prev:
            for k,v in data.items():np.testing.assert_array_equal(v,prev[k])
    else:
        with path.open('xb') as dst:np.savez_compressed(dst,**data)
    write(Q/'models'/(tag+'.json'),dict(arm=a,seed=s,points=points,operating=operating,frames=len(num),
           total_pred=tot,by_original_class_gt_thin_hits_thinhits=cls.tolist(),max_check_error=max(diff),
           sha256=old['sha256'],draws_sha=old['draws_sha'],curves=sha(path),source_boxes=sha(BOX),
           script=sha(Path(__file__)),replay=sha(Path(__file__).with_name('severstal_replay.py')),cpp=sha(CPP)))
    print(stamp(),tag,[round(points[k]['ap'],5) for k in KEYS],flush=True)
if __name__=='__main__':
    if not (Q/'masks.json').exists() or 'verify' in sys.argv:build()
    assert read(Q/'masks.json')['rle_boxes']==sha(BOX)
    groups=read(BOX);fn=kernel();w=draws()
    for s,a in itertools.product(SEEDS,ARMS):
        if not (Q/'models'/f'{a}_s{s}.json').exists():continue
        if (Q/'models'/f'rle_{a}_s{s}.json').exists() and 'verify' not in sys.argv:continue
        replay(a,s,groups,w,fn)

