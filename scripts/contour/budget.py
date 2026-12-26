"""Combine original unfused 640 THOP convention with conservative counts for nonmodule arithmetic."""
from models.contour.evidence import POOL,REFINE
from models.contour import forest,axis
import torch
from copy import deepcopy
from thop import profile


def axis_cost(m):
    assert isinstance(m,axis.AxisEstimator) and REFINE==24
    with torch.no_grad():
        example=(torch.zeros(REFINE,2,37,8),torch.ones(REFINE,4),torch.ones(REFINE,4))
        macs,_=profile(deepcopy(m).cpu().eval(),inputs=example,verbose=False)
    # Independent lower check on convolution and linear weights at the actual proposal cap.
    dense=REFINE*4*2*(37*3*(8*16+16*16+16*8)+149*32+32*16+16*2)
    assert round(2*macs)>=dense
    # Reserve arithmetic for activation functions, normalization, side transforms and log scales.
    return dict(trainable=sum(p.numel() for p in m.parameters()),
                constants=sum(t.numel() for t in m.buffers()),
                module_ops=round(2*macs),dense_ops=dense,
                reserve=REFINE*4*(37*40*40+5000))


def extra(model=None,trees=None,photo=True,geometry=True):
    assert POOL==128 and REFINE==24
    # Fixed upper limits apply at 640 (8400 locations), even when fewer detections are present.
    # Comparisons, simple transforms and index operations are included as a separate proxy.
    bounds={
        "raw_top_score_and_selection":8400*160,
        "top_side_softmax_and_gather":(POOL+REFINE)*4*16*100,
        "single_channel_resize":200*200*32,
        "box_geometry_and_clip":REFINE*2000,
    }
    if geometry:
        bounds.update(candidate_pairs=REFINE*POOL*180,conflicts=REFINE*REFINE*120,
                      side_stats=REFINE*4*16*160,aggregate=REFINE*2400)
    if photo:
        bounds.update(sampling_and_texture=REFINE*37*37*360,profile_summary=REFINE*2*37*1600)
    params=0
    audit={}
    if model is not None:
        assert photo
        a=axis_cost(model)
        params+=a["trainable"]+a["constants"]
        bounds["axis_640"]=a["module_ops"]+a["reserve"]
        audit["axis"]=a
    if trees is not None:
        for key,count in (("box",4),("score",1)):
            if not any(k.startswith(key+"_") for k in trees): continue
            a=forest.validate(forest.read(trees,key))
            params+=a["constants"]
            bounds[key+"_trees"]=REFINE*count*(a["trees"]*(10*a["depth"]+3)+2500)
            audit[key]=a
    return dict(parameters=params,ops=sum(bounds.values()),segments=bounds,audit=audit,
                convention="Unfused THOP times two plus explicit reserves, including non-neural scalar work. "
                           "All tree arrays and side network buffers counted as parameter equivalents. "
                           "Native NMS is common. The reserves are engineering estimates, not timing or instruction counts.")


def validate(cost,detector=(1863714,4788992000),reference=(2591010,6504960000)):
    total=[detector[i]+cost[k] for i,k in enumerate(("parameters","ops"))]
    reduction=[100*(1.-a/b) for a,b in zip(total,reference,strict=True)]
    assert min(reduction)>=25.
    return dict(cost=cost,base=list(detector),total=total,reference=list(reference),reduction=reduction)
