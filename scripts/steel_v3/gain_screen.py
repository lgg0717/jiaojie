"""Original-view, outer-trained student comparison of strip integral decoding."""
from scripts.steel_v3 import gain_fit as T
from scripts.steel_v3.gain_fit import C,M,B,RUN,OUT,LOCK
from scripts.metrics import groups,common_errors
from scripts.contour_nested import score as S
from ultralytics.utils.nms import non_max_suppression
from ultralytics.nn.tasks import load_checkpoint
import numpy as np,torch,sys
ARMS=("student",*M.ARMS)
KEY="slender_without_dominant"

def nms(y):
    return [a.cpu().numpy() for a in non_max_suppression(y,.001,.70,multi_label=True,max_det=300)]

def path(ds,k,arm):return RUN/ds/"outer"/f"{arm}_{k}.npz"
def rows(path,names):
    with np.load(path,allow_pickle=False) as a:
        assert names==a["names"].tolist() and a["n"].sum()==len(a["rows"])
        return list(np.split(a["rows"],np.cumsum(a["n"])[:-1]))

def read_all(heads,y,x,arms=M.ARMS):
    out={}
    full=heads["gain"]
    base=full.localize(y,x)
    for q in arms:
        if q in heads: out[q]=heads[q](y,x)
        else:out[q]=full.emit(y,base,q)
    return out

@torch.inference_mode()
def capture(ds,k,names,t,pix):
    net=C.R/f"nested_{ds}_student{k}"
    weight=net/"weights/last.pt"
    assert C.load(net/"record.json")["last"]==C.sha(weight)
    ns,o,p=C.training_obs(ds,k,"student")
    assert names==ns and C.load(p.parent/"receipt.json")["model"]==C.sha(weight)
    model,ck=load_checkpoint(weight,device="cuda:0",fuse=True)
    assert ck["training_only"] and ck["epoch"]==59 and ck["nesting"]==(ds,"student",k)
    model.float().eval().requires_grad_(False)
    m={a:T.restore(ds,k,912+k,a) for a in M.TYPES}
    result={a:[] for a in ARMS}
    for j in range(0,len(names),8):
        x=B.pixels(ds,names[j:j+8],t,pix)
        y=model(x)[0]
        out=read_all(m,y,x)
        result["student"].extend(nms(y.clone()))
        for q,z in out.items():
            assert z.isfinite().all() and (z[:,2:4]>0).all()
            result[q].extend(nms(z))
    for q,n,z in zip(result["student"],o["count"],o["native"],strict=True):
        np.testing.assert_array_equal(q,z[:n])
    for q,v in result.items():
        C.save_np(path(ds,k,q),names=np.asarray(names),rows=np.concatenate(v),n=np.asarray(list(map(len,v))))
    print(C.stamp(),ds,k,len(ns),"inference and archived raw detections matched",flush=True)

def run(ds,replay):
    T.check(ds,"outer")
    t,pix=B.table(ds)
    target=OUT/ds/"screen.json"
    if replay:assert target.is_file()
    files=[];labels=[];splits=[]
    for k in range(3):
        for q in M.TYPES:
            f=T.receipt(ds,k,912+k,q)
            r=C.load(f)
            assert r["lock"]==C.sha(LOCK) and r["sha"]==C.sha(f.with_suffix(".npz"))
            assert r["sampling"]["images"]==len(B.membership(ds,k))
            files.extend((f,f.with_suffix(".npz")))
        ns=B.L.split(ds,"student",k)["held"]
        if not replay:capture(ds,k,ns,t,pix)
        splits.append(ns);labels.append(C.labels(ds,ns))
    names,counts,sizes=S.samples(ds)
    curves={};records={};out={};folds={};rates={}
    for a in ARMS:
        frames=[];folds[a]=[]
        for k,n in enumerate(splits):
            p=path(ds,k,a)
            files.append(p)
            r=C.record(ds,labels[k],rows(p,n))
            frames.extend(r["frames"])
            folds[a].append(C.point(r))
        r=dict(r,frames=sorted(frames,key=lambda f:f["name"]))
        assert names==[f["name"] for f in r["frames"]]
        if a in ("student","full","absolute","direct","blind","position","score","aspect"):
            summary,curves[a]=S.evaluate(r,counts)
            out[a]=summary["score"];rates[a]=summary["operating"]
            records[a]=r
            p=RUN/ds/"outer"/(a+"_curves.npz")
            C.save_np(p,**curves[a]);files.append(p)
        else:
            z=C.point(r)
            out[a]=dict(slender=z["slender"],all=z["all"],slender75=z["ap75"],slender_without_dominant=z["residual"])
        print(C.stamp(),a,[round(out[a][i],3) for i in ("slender","all",KEY,"slender75")],flush=True)
    comps={a:S.difference(curves["full"],curves[a]) for a in curves if a!="full"}
    errors={a:common_errors(records[a],records["full"]) for a in comps}
    sd=1.1254420404548982 if ds=="neu" else C.load(OUT/ds/"pre.json")["margin"]
    diff=comps["student"]
    ok=dict(magnitude=diff["slender"]["delta"]>=sd,positive_lower=diff["slender"]["source95"][0]>0,
            all_tolerance=diff["all"]["delta"]>=-.5)
    if ds=="gc10":ok["non_weld"]=diff[KEY]["delta"]>0
    result=dict(training_only=True,files=C.hashes(files),dataset=ds,lock=C.sha(LOCK),folds=folds,
        scores=out,comparisons=comps,source_sizes=sizes,geometry=errors,operating=rates,criteria=ok,
        advance=all(ok.values()),decision="advance" if all(ok.values()) else "stop_train_only")
    C.save(target,result)
    print(result["decision"],ok,diff,flush=True)
if __name__=="__main__":
    T.init();assert sys.argv[1] in ("run","check")
    run(sys.argv[2],sys.argv[1]=="check")
