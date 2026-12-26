"""Inference inputs only. No filenames, annotations, checkpoint identity or source IDs."""
import torch
from torch.nn.functional import interpolate
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xywh2xyxy


POOL = 128
LIMIT = 300
REFINE = 24


def collect(images, outputs, window):
    """Keep native NMS, the most confident raw locations and their side distributions.

    window is (x0, y0, x1, y1) of non-padded content in detector pixels, obtained
    from preprocessing. Boxes stay in the same coordinates as Ultralytics.
    """
    y, raw = outputs
    b, dim, n = y.shape
    h, w = images.shape[-2:]
    assert y.dtype == images.dtype == torch.float32 and h % 32 == w % 32 == 0
    assert raw["boxes"].shape == (b,64,n) and images.shape == (b,3,h,w)
    assert n == 21*(h//32)*(w//32)
    nc = dim-4
    assert 1 < nc <= 32
    dets, indices = non_max_suppression(y, 0.001, 0.70, nc=nc, multi_label=True,
                                       max_det=LIMIT, return_idxs=True)
    assert len(dets) == b
    # Select anchors by the maximum class score. The native predictions are independent of this cap.
    top = y[:,4:].amax(1).topk(POOL,dim=1,sorted=True).indices
    keep = top.new_zeros((b,REFINE))
    native = y.new_zeros((b,LIMIT,6))
    lengths = []
    for i,(rows, ids) in enumerate(zip(dets, indices, strict=True)):
        m = min(len(rows), REFINE)
        if m:
            keep[i,:m] = ids.reshape(-1)[:m]
        native[i,:len(rows)] = rows
        lengths.append(len(rows))
    ids = torch.cat((top,keep),dim=1)
    small = y.transpose(1,2).gather(1, ids.unsqueeze(-1).expand(-1,-1,dim))
    sides = raw["boxes"].transpose(1,2).gather(1, ids.unsqueeze(-1).expand(-1,-1,64))
    dist = sides.unflatten(-1,(4,16)).softmax(-1)
    stride = 8 + 8*(ids >= 16*n//21).int() + 16*(ids >= 20*n//21).int()
    x0,y0,x1,y1 = window
    assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
    mono = interpolate(images[:,0:1,y0:y1,x0:x1],size=(200,200),
                       mode="bilinear",align_corners=False)
    obs = dict(image=mono[:,0].mul(255.).round().byte(), native=native,
               count=torch.as_tensor(lengths,dtype=torch.int32),
               boxes=xywh2xyxy(small[:,:,:4]), scores=small[:,:,4:],
               ids=ids.int(), stride=stride, dfl=dist,
               window=torch.tensor(window,dtype=torch.int32).view(1,4).expand(b,-1))
    return obs, dets
