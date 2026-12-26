"""Held-out outer training folds. These are feasibility checks, never independent trials."""
from scripts.steel_v2 import common as C
from scripts.steel_v3 import phase_fit as F
from scripts.contour_nested import score as S,layout as L
from scripts.crossfit import capture as N
from scripts.metrics import common_errors
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression
from pathlib import Path
import numpy as np,torch,sys
from statistics import stdev
ARMS=("student",*F.D.ARMS)
KEY="slender_without_dominant"

def nms(y):
    rows=non_max_suppression(y,.001,.7,multi_label=True,max_det=300)
    return [s.cpu().numpy() for s in rows]

def packed(ds,k,arm):
    return F.RUN/ds/"outer"/f"{k}_{arm}.npz"

def read(path,names):
    with np.load(path,allow_pickle=False) as z:
        assert z["names"].tolist()==names and len(z["rows"])==z["n"].sum()
        return np.split(z["rows"],np.cumsum(z["n"])[:-1])

@torch.inference_mode()
def capture(ds,k,names):
    folder=C.R/f"nested_{ds}_student{k}"
    model=folder/"weights/last.pt"
    assert C.load(folder/"membership.json")==L.split(ds,"student",k)
    ref=C.load(folder/"record.json")
    assert ref["last"]==C.sha(model) and ref["updates"]>0 and ref["epochs"]==60 and not ref["spec"]["val"]
    m,ck=load_checkpoint(model,device="cuda:0",fuse=True)
    assert ck["training_only"] and ck["epoch"]==59 and ck["nesting"]==(ds,"student",k)
    assert m.model[-1].dfl.mode=="span"
    m.float().eval()
    dec={q:F.decoder(ds,k,q,"cuda") for q in ARMS[1:]}
    ns,o,_=C.training_obs(ds,k,"student")
    assert ns==names
    result={q:[] for q in ARMS}
    if ds=="gc10":
        from scripts.contour_gc import candidates as G
        table=G.part.table();images=G.part.training_pixels()
    for j in range(0,len(names),8):
        sub=names[j:j+8]
        x=N.pixels(sub) if ds=="neu" else G.train_image(images,[table[n]["index"] for n in sub])
        y,raw=m(x)
        steps=m.model[-1].strides.view(1,-1,1)
        assert y.shape[-1]==steps.shape[1]
        result["student"].extend(nms(y))
        for q,op in dec.items():
            z=op(y,raw,steps)
            assert z.isfinite().all() and (z[:,2:4]>0).all()
            result[q].extend(nms(z))
    for a,n,t in zip(result["student"],o["count"],o["native"],strict=True):np.testing.assert_array_equal(a,t[:n])
    for q,rows in result.items():
        C.save_np(packed(ds,k,q),names=np.asarray(names),n=np.asarray(list(map(len,rows))),rows=np.concatenate(rows))
    print(C.stamp(),ds,k,"inference and baseline match",flush=True)

def run(ds,replay):
    F.gate(ds)
    dest=F.OUT/ds/"screen.json"
    if replay:assert dest.exists()
    names,counts,sizes=S.samples(ds)
    cache=[];data={q:[] for q in ARMS};folds={q:[] for q in ARMS}
    for k in range(3):
        ns=L.split(ds,"student",k)["held"]
        cache.extend(F.paths(ds,k)); C.check(C.load(F.paths(ds,k)[1])["train"]["files"])
        if not replay:capture(ds,k,ns)
        ann=C.labels(ds,ns)
        for arm in ARMS:
            cache.append(packed(ds,k,arm))
            r=C.record(ds,ann,read(cache[-1],ns))
            data[arm]+=r["frames"];folds[arm].append(C.point(r))
    scores={};curves={};rates={};direct={}
    for arm in ARMS:
        r=dict(r,frames=sorted(data.pop(arm),key=lambda f:f["name"]))
        assert [t["name"] for t in r["frames"]]==names
        if arm in ("student","full"):
            ev,curves[arm]=S.evaluate(r,counts)
            direct[arm]=r;rates[arm]=ev["operating"]
            scores[arm]=ev["score"]
            C.save_np(F.RUN/ds/"outer"/(arm+"_curves.npz"),**curves[arm])
        else:
            pt=C.point(r)
            scores[arm]=dict(all=pt["all"],slender=pt["slender"],slender_without_dominant=pt["residual"],slender75=pt["ap75"])
        print(arm,{k:round(v,4) for k,v in scores[arm].items()},flush=True)
    diff=S.difference(curves["full"],curves["student"])
    margin=1.1254420404548982 if ds=="neu" else C.load(F.OUT/ds/"pre.json")["margin"]
    ok=dict(amplitude=diff["slender"]["delta"]>=margin,lower=diff["slender"]["source95"][0]>0,
        all_tolerance=diff["all"]["delta"]>=-.5)
    if ds=="gc10":ok["non_weld"]=diff[KEY]["delta"]>0
    result=dict(dataset=ds,lock=C.sha(F.NEU),train_only=True,folds=folds,sources=sizes,scores=scores,
         delta=diff,operating=rates,controls_are_descriptive=True,margin=margin,conditions=ok,advance=all(ok.values()),
         decision="advance" if all(ok.values()) else "stop_train_only",files=C.hashes(cache),
         matched=common_errors(direct["student"],direct["full"]))
    C.save(dest,result)
    print(result["decision"],ok,diff,flush=True)
if __name__=="__main__":
    C.guard();torch.set_num_threads(2)
    assert sys.argv[1] in ("check","run")
    run(sys.argv[2],sys.argv[1]=="check")
