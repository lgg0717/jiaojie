"""Change the features, retain an identical head. Training-image counterfactuals, no SGD."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from models.transverse.projection import component,energy,dot,sanity
from scripts.transverse.initialize import compute,pretrained,state_hash,convert,read_images,setup
from scripts.continuity.parts import (WORK as PRE,checked,xywh2xyxy,cells,overlap,support,
    ROOT,RUNS,DATA,read_json,digest,now,save,table,LEVEL)
from scripts.chord.pilot import LOCK as PRIOR

REPORT=ROOT/"reports/transverse"
WORK=RUNS/"transverse/pilot"
LOCK=REPORT/"features_lock.json"
CHOICE=dict(parent="fullspan",loss="span",compression="depthwise")


def signatures():
    files=(Path(__file__),PRIOR,REPORT/"特征干预记录.md",ROOT/"models/transverse/projection.py",
           ROOT/"scripts/transverse/initialize.py",ROOT/"scripts/peer/prepare.py",
           ROOT/"scripts/continuity/parts.py",ROOT/"scripts/chord/pilot.py",
           ROOT/"reports/chord/pilot.json",ROOT/"reports/chord/训练图结果.md")
    sig={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    for name,h in read_json(PRIOR)["files"].items():
        assert digest(ROOT/name)==h
        sig[name]=h
    for ds in DATA:
        path=RUNS/f"{ds}_fullspan_s42/validation/metrics.json"
        sig[path.relative_to(ROOT).as_posix()]=digest(path)
    return sig


def initialize(ds,part):
    d=WORK/ds
    if (d/"init.json").is_file():
        r=read_json(d/"init.json")
        assert r["lock"]==digest(LOCK) and digest(d/"moments.npz")==r["moments"]
        from scripts.peer.prepare import generic
        return r,generic(d/"moments.npz")
    start=perf_counter()
    params,meta,moments=compute(ds,42,CHOICE)
    assert not (set(meta["fit"])&{x.name for x,_,_ in part})
    d.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(d/"moments.npz",**{key+"/full":v["full"].numpy() for key,v in moments.items()})
    meta.update(lock=digest(LOCK),moments=digest(d/"moments.npz"),at=now(),seconds=perf_counter()-start)
    (d/"init.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return meta,moments


def measure(ds):
    d=WORK/ds
    if (d/"record.json").is_file():
        assert valid(ds)
        return
    _,part=checked(ds)
    print(now(),"rebuilding from best weights",ds,flush=True)
    meta,moments=initialize(ds,part)
    teacher,path=pretrained(ds,42,"fullspan",torch.device("cpu"))
    student,dense=convert(teacher,moments)
    assert state_hash(student)==meta["initial_state_sha256"] and state_hash(teacher)==meta["parent_state"]
    del dense,moments
    with np.load(PRE/f"{ds}.npz",allow_pickle=False) as z:
        desc,gt,ptr,pos=[z[k] for k in ("names","truths","index","cells")]
    out,stats=intervene(ds,teacher.eval().cuda(),student.eval().cuda(),part,desc,gt,ptr,pos)
    assert np.isfinite(out).all() and np.isfinite(stats).all()
    assert out[:,:,4].min()>=0 and out[:,:,4].max()<=1 and stats.min()>=0
    assert ((stats[:,1:]<=stats[:,0:1]*1.00001+1e-6)).all()
    np.savez_compressed(d/"head.npz",lock=digest(LOCK),pred=out,squares=stats)
    rec=dict(time=now(),files={f:digest(d/f) for f in ("moments.npz","init.json","head.npz")},lock=digest(LOCK))
    (d/"record.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf8")
    print(now(),ds,len(pos),"internal grid positions saved",flush=True)


@torch.inference_mode()
def intervene(ds,t,s,part,desc,gt,ptr,pos):
    out=np.full((5,len(pos),5),np.nan,dtype=np.float32)
    stats=np.full((len(pos),3),np.nan,dtype=np.float32)
    for j,(batch,labels,thin) in enumerate(read_images(ds,part,2)):
        x=batch.cuda()
        target,old=t(x)
        native,new=s(x)
        head=t.model[-1]
        source=old["feats"]
        y=new["feats"]
        prm=[a-b for a,b in zip(y,source,strict=True)]
        answers=[target,native,head(y)[0]]
        norms=[torch.cat([dot(r,r).flatten(1) for r in prm],1)]
        assert target.shape==(len(batch),4+len(t.names),8400)
        if not j:
            torch.testing.assert_close(head(source)[0],target,atol=0,rtol=0)
        for axis in (0,1):
            pieces=[component(r,u,axis) for r,u in zip(prm,source)]
            norms.append(torch.cat([dot(z,z).flatten(1) for z in pieces],1))
            answers.append(head([a-b for a,b in zip(y,pieces)])[0])
        norms=torch.stack(norms,2)
        for k,r in enumerate(desc):
            m=int(r[0])-j*2
            if not 0<=m<len(batch): continue
            idx=int(r[2])-1
            assert r[1]==part[m+j*2][0].name and int(r[5])==int(thin[m,idx])
            np.testing.assert_allclose(gt[k],xywh2xyxy(labels[m,idx:idx+1,1:])[0].numpy(),atol=1e-5)
            seg=slice(*ptr[k:k+2])
            at=torch.as_tensor(pos[seg],device="cuda")
            cls=int(labels[m,idx,0])
            assert t.names[cls]==r[4]
            q=torch.stack([a[m].index_select(1,at).T for a in answers])
            vals=torch.cat([xywh2xyxy(q[:,:,:4]),q[:,:,[4+cls]]],2)
            out[:,seg]=vals.cpu().numpy()
            stats[seg]=norms[m].index_select(0,at).cpu().numpy()
    return out,stats


def valid(ds):
    d=WORK/ds
    a=read_json(d/"record.json")
    assert digest(LOCK)==a["lock"]==read_json(d/"init.json")["lock"]
    assert all(digest(d/f)==h for f,h in a["files"].items())
    return digest(d/"record.json")


def main(mode):
    torch.set_num_threads(1)
    sanity()
    if mode=="unit": return
    if mode=="lock":
        assert not LOCK.exists() and not WORK.exists()
        z=dict(time=now(),files=signatures())
        with LOCK.open("x",encoding="utf8") as f:
            json.dump(z,f,allow_nan=False,indent=2,ensure_ascii=False)
        print(z["time"],digest(LOCK),flush=True)
        return
    assert read_json(LOCK)["files"]==signatures()
    if mode=="measure":
        setup()
        for ds in DATA: measure(ds)
    elif mode=="verify":
        for ds in DATA: print(ds,valid(ds))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("unit","lock","measure","verify"))
    main(parser.parse_args().action)
