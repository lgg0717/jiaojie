"""Assemble numerical archives from signed sources. Check the optional kernel on training observations."""
from scripts.steel_unified import study as B
from scripts.steel_unified.study import T,OUT,RUN,C,Path,sys,K,U,A,np,torch,DS
from models.steel_unified import runtime as R,native as N
from models.steel_v2 import runtime as V
def folder(d,s):return RUN/"bundles"/f"{d}_s{s}"
def put(p,src):
    if not p.exists():
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open("xb") as f:f.write(src.read_bytes())
    assert C.sha(src)==C.sha(p)
def pack(d,s):
    root=folder(d,s)
    p=A.P.folder(d,s,"flat","best")
    a=C.load(p/"manifest.json")
    assert a["seed"]==s and a["dataset"]==d and a["role"]=="best"
    assert C.sha(p/"detector.npz")==a["files"]["detector.npz"]
    for name,f in zip(R.FILES,[T.axis(d,s),p/"detector.npz",T.folder(d,s)/"trees.npz"],strict=True):
        put(root/name,f)
    C.save(root/"manifest.json",dict(format="unified-1",dataset=d,seed=s,names=C.NAMES[d],config=R.CONFIG,
           batch8_reference=C.sha(B.path(d,"best",s,"unified")),source=a["source"],epoch=a["epoch"],
           lock=C.sha(B.LOCK),files={k:C.sha(root/k) for k in R.FILES}))
def probe(d,s):
    net,t,_=B.attach(d,s)
    fast=N.Kernel(net,t)
    kernel=K.Kernel()
    win=C.WINDOW[d]
    idx=s-42
    rows,y,im,p=T.S.read(d,idx,"original","student")
    same=0;points=0;dev=0.;maxerr=0.
    for j in range(0,len(rows),8):
        a=rows[j:j+8];b=im[j:j+8]
        g=U.measure(U.E.stack(a),win,b,net,kernel)
        update=U.update(a,win,b,net,t,kernel)
        ref=U.E.apply(a,win,update,**R.CONFIG)
        start=0
        for r,w,v in zip(a,b,ref,strict=True):
            r=N.N.f32(r)
            z=fast.features(r,win,w)
            h=g[start:start+len(z)]
            start+=len(z)
            dev=max(dev,float(np.abs(z-h).max(initial=0)))
            np.testing.assert_allclose(z,h,rtol=.0002,atol=.00003)
            q=fast.apply(r,win,h,**R.CONFIG)
            np.testing.assert_array_equal(q,v)
            u=fast.apply(r,win,z,**R.CONFIG)
            same+=int(np.array_equal(u,v));points+=len(z)
            if u.shape==v.shape:maxerr=max(maxerr,float(np.abs(u-v).max(initial=0)))
        assert start==len(g)
    info=dict(train_only=True,seed=s,ds=d,images=len(rows),identical=same,measured_boxes=points,
              peak_descriptor_error=dev,max_row_change_same_shape=maxerr,geometry_equal=True,
              sources=C.hashes([p,folder(d,s)/"manifest.json",N.checked(),Path(N.__file__),Path(R.__file__),*N.FILES]))
    C.save(OUT/d/f"probe{s}.json",info)
    print(d,s,points,len(rows),same,dev,maxerr,flush=True)
if __name__=="__main__":
    T.init()
    assert B.permit()==R.CONFIG
    for d in DS:
        assert C.load(OUT/d/"best.json")["decision"]["accepted"]
        for s in C.SEEDS:
            pack(d,s);probe(d,s)
