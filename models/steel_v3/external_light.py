"""Build only the LightSDD n path from the pinned author checkout, on the project's training engine."""
import ast
import hashlib
import math
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from ultralytics.nn.modules.block import Bottleneck, C2f, C3, DFL
from ultralytics.nn.modules.conv import Conv, autopad
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.tal import dist2bbox, make_anchors
from ultralytics.utils.torch_utils import initialize_weights

BASE = Path(__file__).resolve().parents[2]/"runs/steel_v3/horizontal/sources/LightSDD/ultralytics"
SPEC = BASE/"cfg/models/yolo11-LSCD+PKI.yaml"


def _definitions(path, digest, wanted):
    # The fork imports many unrelated optional operators. Only load the declarations used by this YAML.
    p = BASE/"nn"/path
    data = p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==digest
    nodes = [x for x in ast.parse(data).body if isinstance(x,ast.ClassDef) and x.name in wanted]
    assert [x.name for x in nodes]==wanted
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),"exec"),globals())


_definitions("modules/block.py","78ab5d81e768195bdbf16810ffd5f67c8061089bdafcc227eb3d2d47b0fdfe19",["C3k2","C3k"])
_definitions("extra_modules/block.py","a583e4d2c25db8ceb452a59a2d3a9ffabc7702d89be95075ede17193ad2d679b",
             ["PKIModule_CAA","PKIModule","C3k_PKIModule","C3k2_PKIModule"])
_definitions("extra_modules/head.py","0eefb41a7ee00afbbf4590942a20db2b6b31eeb714342d1ec04f583829025a54",
             ["Scale","Conv_GN","Detect_LSCD"])


class AlignedLSCD(Detect_LSCD):
    """Translate the original raw list to the 8.4 loss API. Never change decoded values."""
    def _apply(self,fn,*args,**kwargs):
        super()._apply(fn,*args,**kwargs)
        for field in ("stride","anchors","strides"):
            setattr(self,field,fn(getattr(self,field)))
        return self

    def forward(self,x):
        out=super().forward(x)
        if self.export or (not self.training and not self.return_raw):
            return out
        layers=out if self.training else out[1]
        cat=torch.cat([z.flatten(2) for z in layers],-1)
        box,score=cat.split([self.reg_max*4,self.nc],1)
        pred={"boxes":box,"scores":score,"feats":layers}
        return pred if self.training else (out[0],pred)

    return_raw=True


def light(nc):
    assert hashlib.sha256(SPEC.read_bytes()).hexdigest()=="924f7a3eb795c4e7fed0823bcc25751275f07d4f8531c1877f894c8047c336a4"
    cfg=yaml.safe_load(SPEC.read_text(encoding="utf-8-sig"))
    depth,width,limit=cfg["scales"]["n"]
    model=DetectionModel("yolo11n.yaml",nc=nc,verbose=False)
    layers=cfg["backbone"]+cfg["head"]
    template=model.yaml["backbone"]+model.yaml["head"]
    assert len(layers)==len(template)==24 and model.stride.tolist()==[8,16,32]
    for i,(f,n,t,args) in enumerate(layers):
        old=model.model[i]
        if t=="C3k2_PKIModule":
            assert i in (2,4,6,8) and f==-1
            # Author tasks.py inserts repeats at index 2. Preserve every positional YAML argument.
            c2=make_divisible(min(args[0],limit)*width,8)
            m=C3k2_PKIModule(old.cv1.conv.in_channels,c2,max(round(n*depth),1),*args[1:])
        elif t=="Detect_LSCD":
            assert i==23 and f==[16,19,22] and args==["nc",256]
            ch=[model.model[j].cv2.conv.out_channels for j in f]
            assert ch==[64,128,256]
            m=AlignedLSCD(nc,make_divisible(min(args[1],limit)*width,8),ch)
            m.stride=model.stride.clone()
            m.bias_init()
        else:
            assert layers[i]==template[i],(i,layers[i],template[i])
            continue
        m.i,m.f,m.type,m.np=old.i,old.f,t,sum(p.numel() for p in m.parameters())
        model.model[i]=m
    model.yaml=dict(cfg,nc=nc,scale="n",channels=3)
    initialize_weights(model)
    return model
