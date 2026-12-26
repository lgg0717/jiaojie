"""Same-trajectory readouts. Do not score alternatives until both datasets pass.

Use the training validator on the stored full-precision snapshots. The primary
trace must reproduce first. No optimizer, backward, or new data augmentation.
"""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json, argparse, io, csv
from time import perf_counter
from scripts.train import SteelTrainer, write_json, torch, yaml
from scripts.exposure.gate import RUNS,ROOT,REPORT,LOCK,PASSES,digest,read_json,status,identity,history,METRIC,now
from scripts.exposure.states import agree
from scripts.exposure.prepare import load_initial
from scripts.evaluate import evaluate
from scripts.metrics import load_run, summarize
from models.exposure.average import READOUTS
from models.peer.network import new_model
from models.regression import make_criterion

def name_of(source,method):
    ds,_,s=identity(source)
    assert method in READOUTS
    return source if method=='excess' else f'xr_{ds}_{method}_s{s}'

def setup(source,trace):
    root=RUNS/source
    record=read_json(root/'record.json')
    spec=record['spec']
    ds,_,s=identity(source)
    assert spec['dataset']==ds and spec['loss']=='span' and spec['exposure_lock']==digest(LOCK)
    cfg=ROOT/f'configs/{ds}.yaml'
    assert digest(cfg)==spec['code_and_config'][cfg.relative_to(ROOT).as_posix()]
    data=yaml.safe_load(cfg.read_text('utf-8-sig'))
    split='val' if ds=='neu' else 'valid'
    assert 'test' not in data and data['val']=='images/'+split and Path(data['path']).resolve()==ROOT/'data'/ds
    recipe=yaml.safe_load((ROOT/'configs/steel.yaml').read_text('utf-8-sig'))
    recipe.update(yaml.safe_load((ROOT/'configs/transfer.yaml').read_text('utf-8-sig')))
    assert recipe==spec['recipe'] and recipe['split']=='val'
    recipe.update(project=str(trace.parent),name=trace.name,exist_ok=True,data=str(cfg),model='yolo11n.yaml',pretrained=False,seed=s)
    t=SteelTrainer('section','span',recipe,packed_gc10=ds=='gc10')
    t.model=new_model(t.data['nc'],True).to(t.device)
    t.set_model_attributes()
    t.model.criterion=make_criterion(t.model,'span')
    t.model.eval()
    t.stride=32
    t.test_loader=t.get_dataloader(t.data['val'],batch_size=32,rank=-1,mode='val')
    assert len(t.test_loader)==(5 if ds=='neu' else 8)
    assert all(Path(f).parent.resolve()==ROOT/'data'/ds/'images'/split for f in t.test_loader.dataset.im_files)
    t.ema=SimpleNamespace(ema=t.model)
    t.stopper=SimpleNamespace(possible_stop=False)
    t.loss_names=tuple(t.model.criterion.loss_names)
    t.loss_items={n:torch.zeros((),device=t.device)for n in t.loss_names}
    t.loss=torch.zeros((),device=t.device)
    t.amp=True
    t.validator=t.get_validator()
    return t

def restore(source,ep,method,audit):
    f=RUNS/source/f'shadows/epoch{ep:03d}.pt'
    assert audit['files'][f.relative_to(ROOT).as_posix()]==digest(f)
    return torch.load(f,map_location='cpu',weights_only=True)[method]
def build(source,name,method,result,audit):
    root=RUNS/name
    root.mkdir(exist_ok=False)
    (root/'weights').mkdir()
    source_root=RUNS/source
    original=read_json(source_root/'record.json')
    assert original['status']=='completed' and method!='excess'
    best=max(result,key=lambda a:(a['fitness'],a['epoch']))
    for role,e in [('best',best['epoch']),('last',60)]:
        source_file=source_root/f'weights/{role}.pt'
        assert digest(source_file)==original[role+'_sha256']
        payload=torch.load(source_file,map_location='cpu',weights_only=False)
        model=payload.get('ema')
        if model is None:model=payload['model']
        weights=restore(source,e,method,audit)
        model.half().load_state_dict(weights,strict=True)
        # Do not transfer source fitness, training curves or optimizer internals.
        dst=root/f'weights/{role}.pt'
        torch.save(dict(model=model,ema=None,optimizer=None,epoch=-1,train_args=payload['train_args'],
                        version=payload.get('version'),source_detector=source,readout=method,readout_epoch=e),dst)
        agree(dst,weights)
    transfer=read_json(source_root/'transfer.json')
    write_json(root/'transfer.json',{**transfer,'source_trajectory':source,'additional_updates':0})
    spec=deepcopy(original['spec'])
    spec.update(objective=method,trajectory=source)
    rec=dict(spec=spec,status='completed',source=source,readout=method,source_epochs=60,epochs=0,additional_updates=0,
             selection=best['epoch'],best_fitness=best['fitness'],selection_source='training-validator replay',
             best_sha256=digest(root/'weights/best.pt'),last_sha256=digest(root/'weights/last.pt'))
    write_json(root/'record.json',rec)
    return rec

def replay(source,method):
    assert source in PASSES and method in READOUTS
    gate=status()
    assert gate['result']=='complete',gate['result']
    base=RUNS/source
    name=name_of(source,method)
    out=REPORT/'replay'
    out.mkdir(exist_ok=True)
    dest=out/(name+'.json')
    if dest.is_file():
        old=read_json(dest)
        assert old['lock']==digest(LOCK) and all(digest(ROOT/k)==v for k,v in old['files'].items())
        print('already checked',name)
        return
    if method!='excess':
        assert all((out/(q+'.json')).exists() for q in PASSES)
        assert not (RUNS/name).exists()
    audit=read_json(base/'exposure_audit.json')
    start=now()
    tm=perf_counter()
    t=setup(source,RUNS/'tmp'/'replay_exposure'/name)
    stored=history(base)
    curves=[]
    for ep in range(1,61):
        x=restore(source,ep,method,audit)
        t.epoch=ep-1
        t.model.load_state_dict(x,strict=True)
        metrics,fitness=t.validate()
        assert metrics[METRIC]==fitness
        curves.append(dict(epoch=ep,fitness=float(fitness),**metrics))
        if method=='excess':
            ref=stored[ep-1]
            for key in [METRIC,'metrics/mAP50(B)','metrics/precision(B)','metrics/recall(B)']:
                assert abs(metrics[key]-float(ref[key]))<1e-6,(source,ep,key,metrics[key],ref[key])
        if ep%10==0:print(now(),name,ep,fitness,flush=True)
    best=max(curves,key=lambda a:(a['fitness'],a['epoch']))
    if method=='excess':
        assert best['epoch']==audit['best_epoch']
        for role,e in [('best',best['epoch']),('last',60)]:
            agree(base/f'weights/{role}.pt',restore(source,e,method,audit))
    else:
        build(source,name,method,curves,audit)
        del t
        torch.cuda.empty_cache()
        evaluate(name)
    p=RUNS/name
    r=read_json(p/'record.json')
    g=read_json(p/'validation/metrics.json')
    assert summarize(load_run(name))['groups']['slender']['weighted_ap']==g['groups']['slender']['weighted_ap']
    assert r['best_sha256']==g['sha256']==digest(p/'weights/best.pt')
    files=[Path(__file__),base/'exposure_audit.json',base/'results.csv',*(p/f for f in
        ('record.json','transfer.json','weights/best.pt','weights/last.pt','validation/metrics.json','validation/predictions.json.gz'))]
    doc=dict(started=start,finished=now(),seconds=perf_counter()-tm,source=source,method=method,lock=digest(LOCK),
             selection=best,curve=curves,files={f.relative_to(ROOT).as_posix():digest(f)for f in files},additional_updates=0)
    with dest.open('x',encoding='utf8')as f:json.dump(doc,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(now(),name,'replayed',best['epoch'],g['groups']['slender']['weighted_ap'],g['groups']['all']['macro_ap'])
if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=READOUTS)
    p.add_argument("--name",choices=PASSES)
    opt=p.parse_args()
    for n in ([opt.name]if opt.name else PASSES):replay(n,opt.method)
