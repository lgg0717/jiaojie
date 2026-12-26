"""Inspect frozen coordinates and replay a deterministic subset, without changing scores."""
from scripts.steel_v3 import severstal_replay as R, severstal_masks as M, external_eval as A
from scripts.steel_v3.severstal_replay import ROOT,P,Q,sha,read,write
from models.steel_v3 import deploy as D
from pathlib import Path
from types import SimpleNamespace
import torch, numpy as np, cv2, gc, sys

PROTOCOL=Q/'坐标与推理复核约定.md'
START=[0,384,768,1088]
class Inspector:
    def __init__(self,engine,frame):
        self.e=engine;self.frame=frame;self.trace=[];self.maxerr=0.
    def predict(self,bgr,threshold):
        assert threshold==.001
        l=START[len(self.trace)]
        rgb=cv2.resize(self.frame[:,l:l+512,::-1],(2048,1000),interpolation=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(rgb[:,:,::-1],bgr)
        expected=cv2.copyMakeBorder(cv2.resize(rgb,(640,313)),19,20,16,16,cv2.BORDER_CONSTANT,value=(114,114,114))
        x=self.e.tensor(bgr)
        actual=x[0].permute(1,2,0).cpu().numpy()
        err=np.max(np.abs(actual.astype(np.float64)-expected.astype(np.float64)/255))
        self.maxerr=max(self.maxerr,float(err))
        rows=self.e.postprocess(self.e.forward(x),x)
        self.trace.append(rows.copy())
        return self.e.original(rows,threshold)
def geometry():
    labels=read(M.BOX)
    assert sha(M.BOX)==read(Q/'masks.json')['rle_boxes']
    b=np.array([row[1:] for seq in labels.values() for row in seq],np.float64)
    assert b.shape==(19958,4)
    surrogate=SimpleNamespace(window=(16,19,656,332),raw=(1000,2048))
    ext=[];results=[];last=np.zeros(len(b),np.int32)
    for start in START:
        ok=(b[:,0]>=start)&(b[:,2]<=start+512)
        last+=ok
        controls=np.asarray([[0,0,1,1],[511,255,512,256],[0,255,1,256],[511,0,512,1],[0,0,512,256]])+[start,0,start,0]
        expected=np.concatenate([b[ok],controls])
        z=expected.copy()
        z[:,0::2]=(z[:,0::2]-start)*640/512+16
        z[:,1::2]=z[:,1::2]*313/256+19
        raw=np.c_[z,np.full(len(z),.375),np.full(len(z),7)].astype(np.float32)
        mapped=D.Engine.original(surrogate,raw,.001)
        mapped[:,[0,2]]=mapped[:,[0,2]]*(512/2048)+start
        mapped[:,[1,3]]=mapped[:,[1,3]]*(256/1000)
        np.testing.assert_array_equal(mapped[:,4:],raw[:,4:])
        err=np.max(np.abs(mapped[:,:4]-expected),axis=1)
        ext.append(float(err[-5:].max()))
        results.append(dict(start=start,contained=int(ok.sum()),maximum_error=float(err[:-5].max())))
    assert (last>0).sum()==read(Q/'masks.json')['counts']['all_contained']
    return dict(gt=len(b),unique_contained=int((last>0).sum()),contained_instances=int(last.sum()),
          edge_controls=20,edge_max_error=max(ext),windows=results,
          within_limit=max(ext+[t['maximum_error'] for t in results])<=.001)
def independent(raw):
    boxes=[]
    for l,rows in zip(START,raw,strict=True):
        for x1,y1,x2,y2,s,c in rows.astype(np.float64):
            if s<.001:continue
            x1,x2=[l+min(512,max(0,(x-16)*512/640)) for x in (x1,x2)]
            y1,y2=[min(256,max(0,(y-19)*256/313)) for y in (y1,y2)]
            if x2>x1 and y2>y1:boxes.append((x1,y1,x2,y2,s,c))
    filtered=[]
    for row in sorted(boxes,key=lambda w:-w[4]):
        x,y,z,t=row[:4]
        for u,v,r,w,*_ in filtered:
            both=max(0,min(z,r)-max(x,u))*max(0,min(t,w)-max(y,v))
            if 3*both>=(z-x)*(t-y)+(r-u)*(w-v):break
        else:filtered.append(row)
    return np.asarray(filtered,dtype=np.float64).reshape(-1,6)
def compare(a,b):
    eq=np.array_equal(a,b);same=a.shape==b.shape
    if not same:return [False,False,False,None,None,None]
    d=np.abs(a.astype(np.float64)-b.astype(np.float64))
    m,e,c=[float(d[:,sl].max(initial=0)) for sl in (slice(4),4,5)]
    return [eq,True,m<=.001 and e<=1.e-6 and c==0,m,e,c]
def reduce(rows):
    return dict(frames=len(rows),identical=sum(r[0] for r in rows),
           count_disagreement=sum(not r[1] for r in rows),within_limits=sum(r[2] for r in rows),
           max_xyxy_score_class=[max((r[k] for r in rows if r[1]),default=None) for k in (3,4,5)])
@torch.inference_mode()
def replay(a,s,chosen):
    bundle=ROOT/f'runs/steel_v3/devices/gain/gc10_s{s}'
    engine=D.Engine(bundle,a,'cuda:0','fp32','original',False,True,False)
    cached=R.cache(a,s)
    h=sha(cached)
    assert h==read(Q/'models'/f'{a}_s{s}.json')['sha256']
    record=R.load(cached); frames=[record['frames'][j] for j in chosen]
    del record
    manifest=read(P/'manifest.json')['files']
    probes=[];alt=[];direct=[];names=[];pixels=[];counts=[]
    for i,f in zip(chosen,frames,strict=True):
        name=f['name'];names.append(name)
        src=P/'images'/name
        assert manifest[i]['name']==name and manifest[i]['image_sha256']==sha(src)
        check=Inspector(engine,cv2.imdecode(np.frombuffer(src.read_bytes(),np.uint8),cv2.IMREAD_COLOR))
        orig=A.predict_image(check,src)
        reprojected=independent(check.trace)
        old=np.array(f['pred'],dtype=np.float32).reshape(-1,6)
        probes.append(compare(orig,old));alt.append(compare(reprojected,orig));direct.append(compare(reprojected,old))
        counts.append(len(old));pixels.append(check.maxerr)
    result=dict(arm=a,seed=s,files=names,cached=h,boxes=sum(counts),max_input_diff=max(pixels),
                replay_archive=reduce(probes),independent_replay=reduce(alt),independent_archive=reduce(direct))
    result['all_within_limits']=all(t[2] for t in probes+alt+direct) and max(pixels)<=1.e-7
    print(a,s,result['boxes'],result['replay_archive']['identical'],result['all_within_limits'],flush=True)
    return result
def run():
    doc=read(Q/'recorded_during_run.json');R.checkfiles(doc['files'])
    assert A.OUT==P and list(A.TILE_X)==START
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    pos=np.rint(np.linspace(0,6665,33)).astype(int).tolist()
    z=geometry()
    results=[]
    for s in R.SEEDS:
        for a in R.ARMS:
            results.append(replay(a,s,pos))
            gc.collect();torch.cuda.empty_cache()
    assert len({tuple(r['files']) for r in results})==1
    ok=all(r['all_within_limits'] for r in results) and z['within_limit']
    data=dict(passed=ok,scope='software diagnostic, no new accuracy evaluation',positions=pos,
            geometry=z,checks=results,files={p.relative_to(ROOT).as_posix():sha(p) for p in
            (PROTOCOL,Path(__file__),Path(R.__file__),Path(A.__file__),Path(D.__file__),Q/'recorded_during_run.json',M.BOX)})
    write(Q/'geometry.json',data)
    print('reprojection',ok,'exact',sum(r['replay_archive']['identical'] for r in results),'of',9*len(pos))
if __name__=='__main__':run()

