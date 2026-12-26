"""Audit the original external reader against cached outputs, without loading any model."""
from __future__ import annotations
import os,sys,subprocess,ctypes as ct,json,gzip,io,hashlib,itertools
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
from pathlib import Path
from scripts.steel_v3.severstal_source import ROOT,P,Q,write,sha,stamp
from scripts.metrics import match,integrate
CPP=Path(__file__).with_name("severstal_ap.cpp")
WORK=P/'audit'
IOU=np.arange(.50,.951,.05,dtype=np.float32)
N=5000
SEED=20261225
ARMS=('r0','student','gain')
SEEDS=(42,43,44)
KEYS=('all','slender','all_project','slender_project')
def read(p):return json.loads(p.read_text('utf8'))
def checkfiles(files):
    for f,h in files.items():
        assert sha(ROOT/f)==h,f
def kernel():
    src=CPP.resolve()
    cc=Path('C:/msys64/ucrt64/bin/g++.exe')
    lib=WORK/(sha(src)[:20]+'.dll')
    meta=lib.with_suffix('.json')
    if not meta.exists():
        WORK.mkdir(parents=True,exist_ok=True)
        assert not lib.exists()
        flags=['-O3','-std=c++17','-ffp-contract=off','-fno-fast-math','-shared','-static']
        environment=dict(os.environ,PATH=str(cc.parent)+os.pathsep+os.environ['PATH'])
        subprocess.run([str(cc),*flags,str(src),'-o',str(lib)],check=True,env=environment)
        write(meta,dict(source=sha(src),compiler=sha(cc),options=flags,library=sha(lib)))
    opt=read(meta)
    assert opt['library']==sha(lib) and opt['source']==sha(src)
    f=ct.CDLL(str(lib)).ap_draws
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*4+[ct.c_int,ct.c_void_p]
    def run(w,labels,idx,s,project):
        w=np.ascontiguousarray(w,np.uint16)
        labels=np.ascontiguousarray(labels,np.int32)
        idx=np.ascontiguousarray(idx,np.int32)
        s=np.ascontiguousarray(s,np.int8)
        nd,nf=w.shape
        assert labels.shape==(nf,) and s.shape[1]==len(idx) and idx.min(initial=0)>=0 and idx.max(initial=0)<nf
        out=np.empty((nd,len(s)),np.float64)
        assert f(nd,nf,len(idx),len(s),*[v.ctypes.data for v in (w,labels,idx,s)],int(project),out.ctypes.data)==0
        return out
    return run
def original(hit,total):
    tp=np.cumsum(hit)
    r=np.r_[0.,tp/total,1.]
    e=np.r_[1.,tp/np.arange(1,len(tp)+1),0.]
    grid=np.linspace(0,1,101)
    return np.trapezoid(np.interp(grid,r,np.maximum.accumulate(e[::-1])[::-1]),grid)
def stress(fn):
    rng=np.random.default_rng(602)
    ntest=0
    for n in [1,2,4,21,46,400,1200]:
        for rep in range(6):
            idx=rng.integers(0,9,n)
            w=rng.multinomial(9,[1/9]*9,24)
            labels=np.bincount(idx,minlength=9)+rep%2
            w=w[w@labels>0]
            for project in (False,True):
                a=rng.choice([-2,-1,1],size=(3,n),p=[.1,.65,.25])
                a[rep%3,:]=1 if rep%2==0 else -1
                b=fn(w,labels,idx,a,project)
                for j,u in enumerate(w):
                    for k,t in enumerate(a):
                        z=np.repeat(t,u[idx])
                        goal=(integrate if project else original)(z[z!=-2]==1,u@labels)
                        assert abs(goal-b[j,k])<1e-12,(goal,b[j,k])
                        ntest+=1
    print('bootstrap stress cases',ntest)
def draws():
    # Replicate 0 is the observation. File order is fixed across all measurements.
    n=6666
    rng=np.random.default_rng(SEED)
    w=np.empty((N+1,n),np.uint16)
    w[0]=1
    for i in range(1,N+1):
        w[i]=np.bincount(rng.integers(0,n,n),minlength=n)
    return w
def overlap(a,b):
    start=np.maximum(a[:,None,:2],b[None,:,:2])
    end=np.minimum(a[:,None,2:],b[None,:,2:4])
    inter=(end-start).clip(0).prod(2)
    area=lambda a: (a[:,2:4]-a[:,:2]).prod(1)
    return inter/np.maximum(1e-9,area(a)[:,None]+area(b)[None,:]-inter)
def membership(gt):
    wh=gt[:,3:]-gt[:,1:3]
    return wh.max(1)>=4*wh.min(1)
def marks(gt,pr,ov):
    # Full class-agnostic and project-compatible ignore handling.
    keep=membership(gt)
    base=np.ones(len(keep),bool)
    f={'scores':pr[:,4],'targets':np.zeros((len(gt),5)),'classes':np.zeros(len(pr)),'ious':ov}
    a=match(f,base,IOU)
    b=match(f,keep,IOU)
    g=dict(f,targets=f['targets'][keep],ious=ov[keep])
    c=match(g,base[keep],IOU)
    return a,c,b
def decode_label(p):
    q=np.array([list(map(float,t.split())) for t in p.read_text('utf8').splitlines() if t.strip()])
    cls,x,y,w,h=q.T
    return np.column_stack((cls,((x-w/2)*1600).clip(0,1600),((y-h/2)*256).clip(0,256),
                     ((x+w/2)*1600).clip(0,1600),((y+h/2)*256).clip(0,256))).astype(np.float32)
def cache(a,s):return P/'predictions'/f'{a}_s{s}.json.gz'
def load(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
def extract(a,s):
    manifest=read(P/'manifest.json')
    r=load(cache(a,s))
    assert r['arm']==a and r['seed']==s and len(r['frames'])==r['limit']==6666 and r['protocol']==manifest['geometry']
    smoke=P/'predictions'/f'{a}_s{s}_smoke{20 if a=="r0" else 100}.json.gz'
    probe=None
    if smoke.is_file():
        short=load(smoke)['frames']
        probe=dict(length=len(short),identical=sum(u==v for u,v in zip(short,r['frames'])))
    counts=[]; flags=[]; scr=[]; meas=[]; rounded=[]; classes=np.zeros((4,3),int)
    for i,(f,m) in enumerate(zip(r['frames'],manifest['files'],strict=True)):
        assert m['name']==f['name']
        gt=np.asarray(f['gt'],np.float32)
        np.testing.assert_array_equal(gt,decode_label(P/'labels'/(m['name'][:-4]+'.txt')))
        p=np.asarray(f['pred'],np.float32).reshape(-1,6)
        assert np.isfinite(p).all() and (np.diff(p[:,4])<=0).all()
        assert (p[:,:2]>=0).all() and (p[:,2:4]<=[1600,256]).all() and (p[:,2:4]>p[:,:2]).all()
        assert ((p[:,4]>=.001)&(p[:,4]<=1)&(p[:,5]>=0)&(p[:,5]<=9)&(p[:,5]==np.round(p[:,5]))).all()
        thin=membership(gt)
        assert len(gt)==m['gt_count'] and thin.sum()==m['gt_slender']
        mask=(p[:,4]>=.25)
        ov=overlap(gt[:,1:],p)
        allgt,sl,ig=marks(gt,p,ov)
        integer=membership(gt.round())
        if np.any(thin!=integer):
            # Only change AR membership, leave the source coordinates for IoU.
            t=marks(gt.round(),p,ov)[1]
        else:t=sl
        rounded.append((int(integer.sum()),t))
        cc=gt[:,0].astype(int)-1
        for u in range(4):
            classes[u,0]+=(cc==u).sum()
            classes[u,1]+=((cc==u)&thin).sum()
        idx=allgt[mask,0]
        for j in idx[idx>=0]:classes[cc[j],2]+=1
        counts.append([len(gt),int(thin.sum()),int((gt[:,3]-gt[:,1]>512).sum())])
        flags.append([allgt,sl,ig])
        scr.append(p[:,4])
        ok=(allgt[mask,0]>=0).sum()
        tiny=(sl[mask,0]>=0).sum()
        meas.append([int(mask.sum()),ok,tiny,int(thin[idx[idx>=0]].sum()),int((mask.sum()>0)),len(p)])
        assert r['recall25']['all'][i]==float(np.float32(ok/len(gt)))
        assert r['recall25']['slender'][i]==float(np.float32(tiny/max(1,thin.sum())))
    counts=np.array(counts,np.int32)
    v=np.array(meas,np.int32)
    stats=np.column_stack((counts,v))
    pred=np.repeat(np.arange(len(v),dtype=np.int32),v[:,-1])
    order=np.argsort(-np.concatenate(scr),kind='stable')
    true=[np.concatenate(q)[order].T for q in zip(*flags)]
    true.append(np.concatenate([q for _,q in rounded])[order].T)
    code=[np.where(q>=0,1,q).astype('i1') for q in true]
    return stats,pred[order],code,r['metrics'],probe,classes,sum(n for n,_ in rounded)
def analyze(a,s,w,fn):
    stats,idx,(a0,a1,ai,ar),source,probe,classes,ng_int=extract(a,s)
    print(stamp(),a,s,'frames verified',len(idx),flush=True)
    samples={};metrics={}
    maxdiff=0.
    for n,key in enumerate(KEYS):
        labels=stats[:,n%2]
        codes=[a0,a1,a0,ai][n]
        y=fn(w,labels,idx,codes,n>=2)
        # Independent expanded-vector checks on observed and first two bootstrap draws.
        for j in range(3):
            group=w[j,idx]
            for t in range(10):
                e=np.repeat(codes[t],group)
                ref=(original if n<2 else integrate)(e[e!=-2]==1,w[j]@labels)
                maxdiff=max(maxdiff,abs(y[j,t]-ref))
        assert maxdiff<1e-11
        if n<2:
            assert int(labels.sum())==source[key]['gt']
            for k,z in zip(('ap50_95','ap50','ap75'),[y[0].mean(),y[0,0],y[0,5]]):
                assert abs(z-source[key][k])<1e-11,(k,z,source[key][k])
        samples[key]=100*y.mean(1)
        metrics[key]=dict(ap=100*y[0].mean(),ap50=100*y[0,0],ap75=100*y[0,5],by_threshold=(100*y[0]).tolist(),n=int(labels.sum()))
    n,thin,wide,det,hits,thin_hits,thin_common,seen,tot=map(int,stats.sum(0))
    int_scores=np.array([original(t>=0,ng_int) for t in ar])
    operating=dict(conf=.25,all_hits=hits,thin_hits=thin_hits,thin_hits_full_match=thin_common,detections=det,fp=det-hits,
                fp_per_positive_image=(det-hits)/len(stats),precision=100*hits/max(det,1),recall=100*hits/n,
                slender_recall=100*thin_hits/thin,slender_all_first=100*thin_common/thin,frames_with_any_output=seen)
    tag=f'{a}_s{s}'
    z=WORK/(tag+'.npz')
    if z.exists():
        with np.load(z,allow_pickle=False) as prev:
            for k,t in dict(**samples,stats=stats).items():np.testing.assert_array_equal(t,prev[k])
    else:
        with z.open('xb') as f:np.savez_compressed(f,**samples,stats=stats)
    rec=dict(arm=a,seed=s,frames=len(stats),points=metrics,operating=operating,smoke=probe,total_pred=tot,
            boxes_wider_than_tile=wide,by_original_class_gt_thin_hits=classes.tolist(),
            thin_by_rounded_pixels=dict(count=ng_int,ap=100*int_scores.mean()),max_check_error=maxdiff,
            sha256=sha(cache(a,s)),curves=sha(z),script=sha(Path(__file__)),cpp=sha(CPP),draws_sha=hashlib.sha256(w).hexdigest())
    write(Q/'models'/(tag+'.json'),rec)
    print(stamp(),tag,[round(x['ap'],5) for x in metrics.values()],operating,flush=True)
def main():
    checkfiles(read(Q/'recorded_during_run.json')['files'])
    fn=kernel()
    if 'unit' in sys.argv:stress(fn);return
    w=draws()
    for s,a in itertools.product(SEEDS,ARMS):
        if not cache(a,s).exists():continue
        if (Q/'models'/f'{a}_s{s}.json').exists() and 'verify' not in sys.argv:continue
        analyze(a,s,w,fn)
if __name__=='__main__':main()

