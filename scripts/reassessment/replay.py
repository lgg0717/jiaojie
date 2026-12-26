"""Post-publication NEU audit. No modification to the original stopping rule or files."""
from scripts.exposure.replay import (Path,torch,read_json,digest,ROOT,RUNS,LOCK,PASSES,status,setup,
    name_of,now,history,restore,METRIC,agree,build,evaluate,load_run,summarize,perf_counter,json,READOUTS)
import sys
SUPP=ROOT/'reports/reassessment'
STAMP=SUPP/'readout_lock.json'
NEU=tuple(f'xp_neu_excess_s{s}' for s in (42,43,44))
ORDER=('excess','native','flat','length')
def log(*args):
    with (RUNS/'reassessment.log').open('a',encoding='utf-8') as f:print(*args,file=f)
    print(*args,flush=True)

def verified():
    stamp=read_json(STAMP)
    assert stamp['order']==list(ORDER) and stamp['runs']==list(NEU)
    for p,h in stamp['files'].items():assert digest(ROOT/p)==h,p
def freeze():
    assert not STAMP.exists() and status()['result']=='stop_neu'
    assert not any((RUNS/name_of(q,m)).exists() for q in NEU for m in ORDER[1:])
    files=[Path(__file__),SUPP/'追加核查.md',LOCK,ROOT/'scripts/exposure/replay.py',
        ROOT/'scripts/train.py',ROOT/'scripts/evaluate.py',ROOT/'scripts/metrics.py',
        ROOT/'reports/exposure/results.json',*(RUNS/q/'exposure_audit.json' for q in NEU)]
    with STAMP.open('x',encoding='utf8') as f:
        json.dump(dict(time=now(),order=ORDER,runs=NEU,files={p.relative_to(ROOT).as_posix():digest(p) for p in files}),f,ensure_ascii=False,indent=2)
    log(now(),'separate readout audit',digest(STAMP))

def replay(source,method):
    assert source in PASSES and method in READOUTS
    assert source in NEU and status()['result']=='stop_neu'
    verified()
    base=RUNS/source
    name=name_of(source,method)
    out=SUPP/'replay'
    out.mkdir(exist_ok=True)
    dest=out/(name+'.json')
    if dest.is_file():
        old=read_json(dest)
        assert old["supplement"]==digest(STAMP) and old['lock']==digest(LOCK) and all(digest(ROOT/k)==v for k,v in old['files'].items())
        print('already checked',name)
        return
    if method!='excess':
        assert all((out/(q+'.json')).exists() for q in NEU)
        assert not (RUNS/name).exists()
    audit=read_json(base/'exposure_audit.json')
    start=now()
    tm=perf_counter()
    t=setup(source,RUNS/'tmp'/'independent_readout'/name)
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
        if ep%10==0:
            log(now(),name,ep,fitness)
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
    doc=dict(started=start,finished=now(),seconds=perf_counter()-tm,source=source,method=method,lock=digest(LOCK),supplement=digest(STAMP),
             selection=best,curve=curves,files={f.relative_to(ROOT).as_posix():digest(f)for f in files},additional_updates=0)
    with dest.open('x',encoding='utf8')as f:json.dump(doc,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(now(),name,'replayed',best['epoch'],g['groups']['slender']['weighted_ap'],g['groups']['all']['macro_ap'])

if __name__=='__main__':
    torch.set_num_threads(2)
    if not STAMP.exists():freeze()
    for m in ORDER:
        for q in NEU:replay(q,m)
