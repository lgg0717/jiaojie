"""Compare the unmodified and projected crops with common inputs. No detector evaluation or updates."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

from scripts.visibility.observe import REPORT,OUT,training_data,torch,cv2,np,write_json,timestamp,digest
from scripts.visibility.crop import project,install,FIELDS,SIDE,region,TOL
from scripts.status import ROOT,read_json


def geometry():
    rng=np.random.default_rng(20261217)
    samples=0
    for _ in range(4096):
        size=np.array([640,rng.choice([313,640])],dtype=float)
        x,y=np.sort(rng.uniform(size=size.shape+(2,)),axis=0)
        lo,hi=size*x,size*y
        old=rng.uniform(.5,1.5)
        native=rng.uniform(-224,864,2)
        s,q,corner=project(size,lo,hi,old,native)
        assert s<=old and max(s*(hi-lo))<=640+1e-5
        if s<old:
            assert abs(max(s*(hi-lo))-640)<1e-5
        feasible=[]
        for k in range(4):
            origin=-size*np.array([1-k%2,1-k//2])
            start=-s*(lo+origin)
            end=640-s*(hi+origin)
            extent=s*size
            a=np.where(2*extent>=640,640-extent,extent)
            b=640-a
            l=np.maximum(start,a)
            u=np.minimum(end,b)
            assert (u>=l-1e-6).all()
            point=np.maximum(l,np.minimum(native,u))
            feasible.append(np.linalg.norm(native-point))
            if k==corner:
                assert np.allclose(q,point,atol=1e-6,rtol=0)
                cover=np.maximum(0,np.minimum(q+s*size,640)-np.maximum(q-s*size,0))
                assert np.allclose(cover,np.minimum(2*s*size,640))
        assert abs(min(feasible)-np.linalg.norm(native-q))<=1e-6
        samples+=1
    return samples


def verify_pixel_map(images,output,meta):
    """At nonseam, nonpadding integer pixels compare the affine result to direct sampling of the source."""
    xy=np.arange(8,640,31)
    xs,ys=np.meshgrid(xy,xy)
    pix=np.array([xs.ravel(),ys.ravel()]).T
    wh=meta["extent"]
    pos=(pix-meta["seam"])/meta["scale"]
    quadrant=(pos[:,0]>=0).astype(int)+2*(pos[:,1]>=0).astype(int)
    loc=np.where(pos<0,pos+wh,pos)
    ok=((loc>1)&(loc<wh-2)).all(1)
    dif=[]
    for k,image in enumerate(images):
        take=ok&(quadrant==(k^meta["corner"]))
        if not np.any(take):
            continue
        coords=loc[take].astype(np.float32)[:,None,:]
        original=cv2.remap(image,coords,None,cv2.INTER_LINEAR)[:,0]
        x,y=pix[take].T
        dif.extend(abs(output[y,x].astype(int)-original.astype(int)).max(1).tolist())
    # remap and warpAffine quantize interpolation positions differently (up to 1/32 pixel per axis).
    assert dif and max(dif)<=17, max(dif) if dif else None
    return int(len(dif)),int(max(dif)),int(sum(dif))


def check_dataset(ds,limit=None):
    seed=42
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    data=training_data(ds)
    transform=install(data,"axis")
    rows=[]
    image_count=pixels=err=total=0
    inspections=0
    for step,j in enumerate(np.random.default_rng(seed).permutation(len(data))[:limit]):
        first=data.get_image_and_label(int(j))
        plan,params=transform.draw(first)
        images=[p["labels_patch"]["img"] for p in plan["layout"]]
        before=[[x["labels_patch"]["im_file"] for x in plan["layout"]]]
        for mode in ("axis","core"):
            transform.mode=mode
            if mode=="axis":
                # Keep the source/plan alias structure from the native transform.
                lp,pp,ap=deepcopy((first,plan,params))
            else:
                lp,pp,ap=first,plan,params
            result,m=transform.apply(lp,pp,ap,details=True)
            assert result["img"].shape==(640,640,3)
            assert np.array_equal(result["cls"],m["input_classes"][m["ids"]])
            assert result["im_file"]==before[0][0]
            p=m["primary"]
            if p:
                low,high=region(m["originals"][0],m["extent"],m["thin"][:p],mode)
                offset=-m["extent"]*np.array([1-m["corner"]%2,1-m["corner"]//2])
                assert (m["seam"]+m["scale"]*(low+offset)>=-TOL).all()
                assert (m["seam"]+m["scale"]*(high+offset)<=SIDE+TOL).all()
                assert np.all(m["ids"][:p]==np.arange(p))
                amount=m["clipped"][:p,2:]-m["clipped"][:p,:2]
                area=(amount/(m["full"][:p]*m["scale"])).prod(1)
                assert np.all(area>.2499)
                if mode=="axis" and np.any(m["thin"][:p]):
                    assert np.all(area[m["thin"][:p]]>.9999)
                inspections+=p
            if step%8==0:
                n,maximum,e=verify_pixel_map(images,result["img"],m)
                total+=e
                err=max(err,maximum)
                pixels+=n
                image_count+=1
            rows.append([step,int(mode=="axis"),*result["visibility_stats"]])
        # Use the same FIFO sampling and consume no additional random draws, like the original dry run.
    folder=OUT if limit else REPORT
    folder.mkdir(parents=True,exist_ok=True)
    table=np.asarray(rows,dtype=float)
    dest=folder/(ds+"_paired_crops.csv")
    np.savetxt(dest,table,header=",".join(["step","axis",*FIELDS]),delimiter=",",comments="",fmt="%.12g")
    summary=dict(pairs=len(rows)//2,primary_checked=inspections,pixel_checks=pixels,
                 images_checked=image_count,max_pixel_error=err,mean_pixel_error=total/pixels,
                 file=digest(dest))
    for mode,v in (("core",0),("axis",1)):
        summary[mode]=dict(zip(FIELDS,table[table[:,1]==v,2:].sum(0)))
        assert summary[mode]["primary"]==summary[mode]["kept_primary"]
    assert summary["axis"]["native_thin"]==summary["axis"]["thin_full"]
    if not limit:
        assert summary["axis"]["primary"]==dict(neu=3018,gc10=2848)[ds]
        assert summary["axis"]["native_thin"]==dict(neu=559,gc10=561)[ds]
    print(timestamp(),ds,summary,flush=True)
    return summary


def verify():
    proof=read_json(REPORT/"preflight.json")
    assert geometry()==proof["geometric_checks"]
    for rel,h in proof["files"].items():
        assert digest(ROOT/rel)==h,rel
    for ds in ("neu","gc10"):
        path=REPORT/(ds+"_paired_crops.csv")
        s=proof[ds]
        assert s["file"]==digest(path)
        table=np.loadtxt(path,delimiter=",",skiprows=1)
        assert len(table)==s["pairs"]*2
        assert np.array_equal(table[:,0],np.repeat(np.arange(s["pairs"]),2))
        assert np.isfinite(table).all()
        for mode,v in (("core",0),("axis",1)):
            np.testing.assert_allclose(table[table[:,1]==v,2:].sum(0),[s[mode][k] for k in FIELDS],atol=1e-5,rtol=1e-9)
    print("Verified crop geometry and per-image measurements for 3136 primary images")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["smoke","check","verify"])
    mode=ap.parse_args().mode
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if mode=="verify":
        verify()
    else:
        proof=dict(geometric_checks=geometry(),files={f"scripts/visibility/{f}.py":digest(ROOT/f"scripts/visibility/{f}.py") for f in ("crop","check","observe")})
        for ds in ("neu","gc10"):
            proof[ds]=check_dataset(ds,48 if mode=="smoke" else None)
        if mode=="check":
            proof["time"]=timestamp()
            write_json(REPORT/"preflight.json",proof)
