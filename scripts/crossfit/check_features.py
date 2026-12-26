"""Synthetic sanity checks on orientation, empty images, boundaries, and readout training."""
from scripts.crossfit.screen import samples, tab
from models.contour.features import batch_features, apply_rows, REFINE, POOL
from scripts.status import ROOT
import numpy as np
from scripts.metrics import groups


def synthetic(b=64):
    rg = np.random.default_rng(20261223)
    native = np.zeros((b,300,6),np.float32)
    native[:,0,:] = [256.,-8.,352.,678.,.8,5]
    native[:,1,:] = [434.,202.,558.,359.,.6,2]
    scale = np.array([4.,11.,4.,11.])
    native[:,0,:4] += rg.normal(size=(b,4))*scale
    native[:,1,:4] += rg.normal(size=(b,4))*scale
    native[-1] = 0.
    count = np.full(b,2,dtype=int)
    count[-1]=0
    box = np.broadcast_to(native[:,0:1,:4],(b,POOL+REFINE,4)).copy()
    box[:,:POOL] += rg.normal(size=(b,POOL,4))
    box[:,POOL:] = native[:,:REFINE,:4]
    prob = np.zeros((b,POOL+REFINE,6),np.float32)
    prob[:,:POOL,5] = .81
    prob[:,POOL,5] = .8
    prob[:,POOL+1,2] = .6
    dfl = np.full((b,POOL+REFINE,4,16),1./16.,np.float32)
    im = np.full((b,200,200),130,dtype=np.uint8)
    im[:,:,88:92] = 230
    win = np.broadcast_to(np.array([16,16,656,656]),(b,4))
    return dict(native=native,boxes=box,scores=prob,count=count,dfl=dfl,image=im,
                stride=np.full((b,POOL+REFINE),16,np.int32),window=win)


def main():
    obs = synthetic()
    size = len(obs["count"])
    old = obs["native"].copy()
    z = batch_features(obs)
    rows = samples.native(obs)
    dets = apply_rows(rows,z["box"],z["score"])
    for x,y in zip(rows,dets,strict=True):
        np.testing.assert_array_equal(x,y)
    assert not len(dets[-1])
    # Axes exchanged on rectangular proposals should produce identical canonical evidence.
    swapped = dict(obs,native=obs["native"][:,:,[1,0,3,2,4,5]],boxes=obs["boxes"][:,:,[1,0,3,2]],
                   image=obs["image"].transpose(0,2,1))
    other = batch_features(swapped)
    for key in ("features","sides","profiles","photo"):
        np.testing.assert_allclose(z[key][:,:2],other[key][:,:2],rtol=2e-5,atol=1e-5,err_msg=key)
    ann = [dict(name=str(i),targets=[[5,90.,100.,30.,198.],[2,150.,80.,40.,50.]],
                truth=[[256.,19.2,352.,652.8],[432.,192.,560.,352.]],
                size=[200,200],shape=[672,672],source=str(i)) for i in range(size)]
    target = samples.targets(rows,ann,REFINE)
    assert target["thin"][:-1,0].all() and not target["thin"][:,1:].any()
    for photo in (False,True):
        model = tab.fit(z,target,photo)
        q,d = tab.predict(z,model)
        boxes = tab.adjust(z,d)
        s = tab.blend(z,q)
        assert np.isfinite(boxes).all() and np.isfinite(s).all()
        assert np.all(boxes[:-1,:2]>=16.) and np.all(boxes[:-1,:2]<=656.)
        out = apply_rows(rows,boxes,s)
        r = samples.report(samples.evaluate(out,ann))
        assert r["slender"]>0.
        print("synthetic",photo,round(r["slender"],3))
    np.testing.assert_array_equal(obs["native"],old)
    all_ann = samples.annotations(sorted(p.name for p in (ROOT/"data/neu/images/train").glob("*.jpg")))
    assert sum(groups(f)["slender"].sum() for f in all_ann) == 559
    assert sum(len(f["truth"]) for f in all_ann)==3018
    print("PASS")


if __name__=="__main__":
    main()
