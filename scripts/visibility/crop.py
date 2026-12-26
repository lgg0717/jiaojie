"""Projection of a four-image crop onto a primary steel annotation's visible intervals.

This code operates before color changes and flips and never runs during inference.
All units here are resized image pixels. The aspect test uses the original annotation.
"""
from pathlib import Path
import random
import numpy as np
from ultralytics.data.augment import Mosaic, RandomPerspective, CopyPaste

SIDE=640
FIELDS=("calls","primary","native_thin","kept_primary","thin_full","thin_same_axis",
        "ordinary_flipped","all_kept","other_tiles_kept","other_tiles_thin","thin_all_full",
        "scaled_down","changed_corner","seam_shift_px","native_scale","projected_scale","output_padding")
TOL=3e-3


def flag_table(dataset):
    info={}
    # Use the order actually delivered by YOLODataset, including its duplicate-row handling.
    for label in dataset.labels:
        f=Path(label["im_file"])
        assert f.parent.name=="train"
        p=f.parents[2]/"labels/train"/(f.stem+".txt")
        raw=np.fromstring(p.read_text("utf-8-sig"),sep=" ").reshape(-1,5)
        _,keep=np.unique(raw.astype(np.float32),axis=0,return_index=True)
        if len(raw)!=len(keep):
            raw=raw[keep]
        np.testing.assert_allclose(raw,np.hstack((label["cls"],label["bboxes"])),rtol=0,atol=1e-6)
        h,w=label["shape"]
        wh=raw[:,3:]*[w,h]
        info[f.name]=wh.max(1)>=4*wh.min(1)
    assert len(info)==len(dataset)
    return info


def region(boxes,extent,thin,mode):
    """Central inscribed square for AR<4. Long-axis evidence includes the original viewing window."""
    assert mode in ("axis","core")
    wh=boxes[:,2:]*extent
    xy=boxes[:,:2]*extent
    short=wh.min(1,keepdims=True)
    # The common core covers >=1/4 area even at very high AR, above the native area filter.
    half=.5*np.maximum(short,wh/4.)
    low,high=xy-half,xy+half
    if mode=="axis" and np.any(thin):
        # Preserve the longitudinal frame and a half-short-side flank outside each long edge.
        along=wh>short
        low[thin]=np.where(along,0.,xy-short)[thin]
        high[thin]=np.where(along,extent,xy+short)[thin]
    return np.maximum(low.min(0),0),np.minimum(high.max(0),extent)


def project(extent,low,high,scale,seam,side=SIDE):
    """Lexicographic objective: preserve scale, maximize filled area, minimize squared seam displacement."""
    scale_new=min(float(scale),side/float((high-low).max()))
    a=scale_new*extent
    # Maximum coverage by two tiles of width a on each axis.
    fill_lo=np.minimum(a,side-a)
    fill_hi=np.maximum(a,side-a)
    # Row 0 places the primary tile before the seam, row 1 after it.
    offset=np.stack((-extent,np.zeros(2)))
    left=np.maximum(-scale_new*(offset+low),fill_lo)
    right=np.minimum(side-scale_new*(offset+high),fill_hi)
    assert (left<=right+1e-6).all(), (left,right,scale_new,extent,low,high)
    projected=np.clip(seam,left,right)
    slot=np.argmin(np.abs(projected-seam),axis=0)
    q=projected[slot,np.arange(2)]
    return scale_new,q,int(slot[0]+2*slot[1])


def install(dataset,mode):
    outer=dataset.transforms.transforms
    default=outer[0]
    mosaic,copy,affine=default.transforms
    assert isinstance(mosaic,Mosaic) and mosaic.n==4 and mosaic.p==1 and mosaic.imgsz==SIDE
    assert isinstance(copy,CopyPaste) and copy.p==0
    assert isinstance(affine,RandomPerspective) and affine.degrees==affine.shear==affine.perspective==0
    assert affine.scale==.5 and affine.translate==.1 and tuple(affine.size)==(SIDE,SIDE)
    assert outer[1].p==outer[2].p==0
    assert dataset.augment and not dataset.rect
    outer[0]=VisibleCrop(default,mode,flag_table(dataset))
    return outer[0]


class VisibleCrop:
    def __init__(self,default,mode,table):
        self.default=default
        self.mosaic,self.copy,self.affine=default.transforms
        self.mode=mode
        self.table=table

    def draw(self,labels):
        # Consume the identical four-tile and affine random draws as the native transform.
        p=random.uniform(0,1)
        assert p<=self.mosaic.p and self.copy.p==0
        plan=self.mosaic.get_params(labels)
        canvas=np.broadcast_to(np.uint8(0),(2*SIDE,2*SIDE,3))
        params=self.affine.get_params({"img":canvas})
        return plan,params

    def apply(self,labels,plan,params,details=False):
        layout=plan["layout"]
        assert len(layout)==4 and all(tuple(x["img_shape"])==tuple(layout[0]["img_shape"]) for x in layout)
        h,w=layout[0]["img_shape"]
        extent=np.array([w,h],dtype=np.float64)
        assert w==SIDE and h in (313,640)
        originals=[]
        flags=[]
        classes=[]
        for i,item in enumerate(layout):
            src=item["labels_patch"]
            assert src["instances"].normalized and not len(src["instances"].segments)
            originals.append(src["instances"].bboxes.astype(np.float64))
            flags.append(self.table[Path(src["im_file"]).name])
            classes.append(src["cls"])
            assert len(originals[-1])==len(flags[-1])==len(classes[-1])
        primary=len(flags[0])
        joined=np.concatenate(originals,axis=0)
        thin=np.concatenate(flags)
        cls=np.concatenate(classes,axis=0)
        grid=np.array([layout[0]["x2a"],layout[0]["y2a"],1.])
        s0=float(params["scale"])
        initial=params["M"][:2]@grid
        if primary:
            lo,hi=region(originals[0],extent,flags[0],self.mode)
            scale,q,quadrant=project(extent,lo,hi,s0,initial)
        else:
            scale,q,quadrant=s0,initial,0
        # Layout is re-centered before rasterization, preventing a hidden crop at the 2S boundary.
        counter=0
        origin=[]
        for i,item in enumerate(layout):
            slot=i^quadrant
            x=SIDE if slot&1 else SIDE-w
            y=SIDE if slot&2 else SIDE-h
            item.update(x1a=x,y1a=y,x2a=x+w,y2a=y+h,x1b=0,y1b=0,x2b=w,y2b=h,padw=x,padh=y)
            n=len(classes[i])
            item["labels_patch"]["cls"]=np.arange(counter,counter+n,dtype=np.int32).reshape(-1,1)
            counter+=n
            origin.extend([[x-SIDE,y-SIDE]]*n)
        matrix=np.eye(3,dtype=np.float32)
        matrix[0,0]=matrix[1,1]=scale
        matrix[:2,2]=q-SIDE*scale
        params.update(M=matrix,scale=scale)
        labels=self.mosaic.apply_image(labels,plan)
        labels=self.mosaic.apply_instances(labels,plan)
        labels=self.mosaic.apply_semantic(labels,plan)
        labels=self.mosaic.apply_depth(labels,plan)
        labels.pop("mix_labels",None)
        labels=self.copy(labels)
        labels=self.affine.apply_image(labels,params)
        labels=self.affine.apply_instances(labels,params)
        labels=self.affine.apply_semantic(labels,params)
        labels=self.affine.apply_depth(labels,params)
        ids=labels["cls"].reshape(-1).astype(int)
        labels["cls"]=cls[ids]
        assert len(ids)==len(np.unique(ids)) and np.all(ids[:-1]<ids[1:])
        assert np.array_equal(ids[:primary],np.arange(primary))
        # Independent coordinate formula also verifies that restored class labels follow the right box.
        full=joined[:,2:]*extent
        center=joined[:,:2]*extent+np.reshape(np.asarray(origin,dtype=float),(-1,2))
        expected=np.hstack(((center-full/2)*scale+q,(center+full/2)*scale+q))
        clipped=expected.clip(0,SIDE)
        actual=labels["instances"].bboxes
        assert not len(ids) or np.max(abs(actual-clipped[ids]))<TOL
        whole=(abs(clipped[ids]-expected[ids])<TOL).all(1)
        wh=actual[:,2:]-actual[:,:2]
        direction=full[ids].argmax(1)
        ar4=(wh[np.arange(len(ids)),direction]+TOL>=4*wh[np.arange(len(ids)),1-direction])
        ordinary=~flags[0]
        sizes=wh[:primary][ordinary]
        new_thin=(sizes.max(1)>4*sizes.min(1)+TOL)
        # A nearly square native box cannot become more elongated than its native shape after a core crop.
        # On GC10 the 313-pixel resize introduces a small ratio difference for labels close to AR 4.
        if self.mode=="axis":
            assert np.all(whole[:primary][flags[0]])
        covered=np.maximum(0,np.minimum(q+scale*extent,SIDE)-np.maximum(q-scale*extent,0))
        stats=(1,primary,int(flags[0].sum()),int((ids<primary).sum()),
               int(whole[:primary][flags[0]].sum()),int(ar4[:primary][flags[0]].sum()),
               int(new_thin.sum()),len(ids),int((ids>=primary).sum()),int(thin[ids[ids>=primary]].sum()),
               int(whole[thin[ids]].sum()),int(scale<s0-1e-6),int(quadrant!=0),float(np.linalg.norm(q-initial)),
               s0,scale,float(1-covered.prod()/SIDE**2))
        assert len(stats)==len(FIELDS)
        labels["visibility_stats"]=stats
        if details:
            return labels,dict(ids=ids,corner=quadrant,expected=expected,clipped=clipped,scale=scale,seam=q,
                               original_seam=initial,full=full,thin=thin,primary=primary,extent=extent,
                               input_classes=cls,originals=originals)
        return labels

    def __call__(self,labels):
        return self.apply(labels,*self.draw(labels))
