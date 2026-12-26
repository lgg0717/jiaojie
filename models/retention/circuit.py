"""Compact independent intermediate channels of an unmodified YOLO11n detector.

Pairs always use different kernels. No residual, cross-scale, class or DFL output
interface is contracted. Multiple uses of a channel in SPPF are removed together.
"""
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch import nn
from ultralytics.nn.modules import Conv


@dataclass(frozen=True)
class Link:
    first:str
    next:str
    hw:int
    copies:int=1
    tail:bool=False


def pairs(net):
    out=[]
    def link(x,y,h,copies=1,tail=False):
        out.append(Link("model."+str(x),"model."+str(y),h,copies,tail))
    # Downsampling outputs are read by a single C3k2. The previous skip tensors are unchanged.
    for i,h in ((1,160),(3,80),(5,40),(7,20)):
        link(i,f"{i+1}.cv1",h)
    # The downsampling outputs are the first input to the adjacent concatenation.
    for i,h,previous in ((17,40,13),(20,20,10)):
        assert net.model[i+1].f==[-1,previous]
        link(i,f"{i+2}.cv1",h,tail=True)
    for prefix,h in ((2,160),(4,80),(6,40),(8,20),(13,40),(16,80),(19,40),(22,20)):
        stem=f"{prefix}.m.0"
        for s in ([stem+".m.0",stem+".m.1"] if prefix in (6,8,22) else [stem]):
            link(s+".cv1",s+".cv2",h)
    link("9.cv1","9.cv2",20,4)
    link("10.m.0.ffn.0","10.m.0.ffn.1",20)
    for j in range(3):
        link(f"23.cv2.{j}.0",f"23.cv2.{j}.1",80>>j)
    assert net.model[23].f==[16,19,22] and not net.model[9].add
    assert len(set(k for t in out for k in (t.first,t.next)))==2*len(out)
    for t in out:
        a,b=net.get_submodule(t.first),net.get_submodule(t.next)
        assert type(a)==type(b)==Conv and a.conv.bias is None and a.conv.groups==b.conv.groups==1
        assert a.bn.num_features==a.conv.out_channels
        assert b.conv.stride==(1,1)
        assert (b.conv.in_channels>a.conv.out_channels) if t.tail else b.conv.in_channels==t.copies*a.conv.out_channels
    return out


def candidates(net):
    blocks=[]
    for t in pairs(net):
        a,b=net.get_submodule(t.first),net.get_submodule(t.next)
        n=a.conv.out_channels
        assert n%8==0
        if n<16:
            continue
        # Eight channels are physically removed together. Grouping uses no validation data.
        order=torch.argsort(a.bn.weight.detach().abs().cpu(),stable=True).tolist()
        cost=a.conv.weight[0].numel()+b.conv.weight[:,0].numel()*t.copies
        for j in range(0,n,8):
            blocks.append(dict(key=t.first,consumer=t.next,group=j//8,removed=sorted(order[j:j+8]),channels=n,
                params=8*(cost+2),ops=16*cost*t.hw*t.hw,pixels=t.hw*t.hw))
    return blocks


def mask_map(bank,chosen):
    removed={}
    assert len(set(chosen))==len(chosen)
    for k in chosen:
        t=bank[k]
        removed.setdefault(t["key"],[]).extend(t["removed"])
        assert len(set(removed[t["key"]]))==len(removed[t["key"]])<=t["channels"]//2
    return {key:sorted(ids) for key,ids in removed.items()}


def install(net,removed,gain=0.):
    """Only for scoring or training the full graph. Inference uses actual smaller kernels."""
    handles=[]
    for k,ids in removed.items():
        b=net.get_submodule(k)
        n=b.conv.out_channels
        assert len(ids)==len(set(ids)) and min(ids)>=0 and max(ids)<n
        scale=torch.ones((1,n,1,1),device=b.conv.weight.device,dtype=b.conv.weight.dtype)
        scale[:,ids,:,:]=gain
        def mod(module,args,result,s=scale):
            return result*s.to(dtype=result.dtype)
        handles.append(b.register_forward_hook(mod))
    return handles


def uninstall(handles):
    for h in handles:
        h.remove()


def take(parameter,index,dim):
    return nn.Parameter(parameter.detach().index_select(dim,index).contiguous(),
                        requires_grad=parameter.requires_grad)


def compact(net,removed):
    """Materialize an ordinary inference graph. Preserve every unrelated weight and BN setting."""
    graph=deepcopy(net)
    available={p.first:p for p in pairs(net)}
    assert set(removed)<=available.keys()
    for k,ids in removed.items():
        t=available[k]
        a,b=graph.get_submodule(k),graph.get_submodule(t.next)
        assert not a._forward_hooks
        n=a.conv.out_channels
        assert 0<len(ids)<=n//2 and len(ids)%8==0 and len(ids)==len(set(ids))
        keep=[q for q in range(n) if q not in ids]
        assert len(keep)==n-len(ids)
        source=[j*n+i for j in range(t.copies) for i in keep]
        if t.tail:
            source+=list(range(n,b.conv.in_channels))
        device=a.conv.weight.device
        ii=torch.tensor(keep,dtype=torch.long,device=device)
        jj=torch.tensor(source,dtype=torch.long,device=device)
        a.conv.weight=take(a.conv.weight,ii,0)
        a.conv.out_channels=len(keep)
        norm=a.bn
        norm.weight=take(norm.weight,ii,0)
        norm.bias=take(norm.bias,ii,0)
        norm.running_mean=norm.running_mean.index_select(0,ii).contiguous()
        norm.running_var=norm.running_var.index_select(0,ii).contiguous()
        norm.num_features=len(keep)
        b.conv.weight=take(b.conv.weight,jj,1)
        b.conv.in_channels=len(source)
    graph.yaml=deepcopy(net.yaml)
    graph.yaml["steel_architecture"]="retained" if removed else "r0"
    if removed:
        graph.yaml["retention_removed"]=deepcopy(removed)
    for item in graph.model:
        item.np=sum(x.numel() for x in item.parameters())
    pairs(graph)
    return graph
