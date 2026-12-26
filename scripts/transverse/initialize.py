"""Prepare a student from one previously selected source checkpoint and 192 training images."""
from copy import deepcopy
import torch
from scripts.edge_init import NC,load_checkpoint,state_hash,RUNS,digest,read_json
from scripts.peer.prepare import (full_moments,setup,sample_set,convert,new_model,DEFAULT_CFG,
                                  verify_model,profile_model,BASE,make_criterion,ROOT,read_images)


def pretrained(ds, s, variant, device):
    assert ds in NC and s in (42, 43, 44) and variant in ("fullspan", "r0")
    folder = RUNS / f"{ds}_{variant}_s{s}"
    meta = read_json(folder / "record.json")
    path = folder / "weights/best.pt"
    assert meta["status"] == "completed" and meta["epochs"] == 100 and meta["best_sha256"] == digest(path) == read_json(folder / "validation/metrics.json")["sha256"]
    old = load_checkpoint(path, device=device, fuse=False)[0].float().eval().requires_grad_(False)
    assert old.yaml["steel_architecture"] == "r0" and old.model[-1].nc == NC[ds]
    assert getattr(old.model[-1].dfl, "mode", "base") == {"fullspan": "span", "r0": "base"}[variant]
    return old, path


def compute(ds,s,ver):
    setup()
    parent,path=pretrained(ds,s,ver["parent"],torch.device("cpu"))
    initial=state_hash(parent)
    compact=ver["compression"]=="depthwise"
    source,test=sample_set(ds)
    root=RUNS/"section/pilot"/ds
    prev=read_json(root/"record.json")
    assert [z[0].name for z in source]==prev["fit"]
    assert [z[0].name for z in test]==prev["hold"]
    stats=None
    if compact:
        stats=full_moments(parent,ds,source)
        net,dense=convert(parent,stats)
    else:
        net=parent
        dense=parent
    assert state_hash(parent)==initial
    restored=new_model(parent.model[-1].nc,compact)
    restored.load_state_dict(net.state_dict(),strict=True)
    assert state_hash(net)==state_hash(restored)
    restored.args=deepcopy(DEFAULT_CFG)
    if ver["loss"]=="span":
        restored.criterion=make_criterion(restored,"span")
    restored.criterion=None
    restored.eval()
    p=verify_model(restored,parent.model[-1].nc,compact)
    n,g=profile_model(restored)
    assert p==n
    ops=g+(51200 if ver["loss"]=="span" else 0)
    if not compact:
        assert (n,ops)==BASE[ds]
    else:
        assert p==prev["graph"]["parameters"] and ops==prev["graph"]["ops"]-(0 if ver["loss"]=="span" else 51200)
        assert 4*n<=3*BASE[ds][0] and 4*ops<=3*BASE[ds][1]
    x=next(read_images(ds,test,2))[0]
    with torch.inference_mode():
        a=net(x)[0]
        b=restored(x)[0]
        c=dense(x)[0]
        assert torch.isfinite(b).all()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        gap=float((b-c).abs().max())
        assert gap<.08,gap
    assert state_hash(net)==state_hash(restored)
    params={k:v.detach().cpu().contiguous() for k,v in restored.state_dict().items()}
    return params,dict(parent=path.relative_to(ROOT).as_posix(),parent_sha256=digest(path),parent_state=initial,
              initial_state_sha256=state_hash(restored),parameters=p,ops=ops,compact=compact,mode=ver["compression"],
              fit=[z[0].name for z in source] if compact else [],dense_gap=gap,restoration_equal=True),stats
