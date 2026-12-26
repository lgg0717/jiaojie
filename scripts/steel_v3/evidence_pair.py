"""Independent same-forward diagnostic. Never writes the historical development tree."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from scripts.steel_v3 import gain_matched as G, gain_formal_native as F
from scripts.steel_v3.gain_formal_native import R,S,A,H,T,C,OUT,RUN,ST,M
from scripts.bootstrap import bootstrap_counts
from pathlib import Path
import numpy as np,sys,torch,hashlib
Q=OUT.parent/'independent'
WORK=RUN.parent/'evidence_pair'
LOCK=Q/'paired_lock.json'
def setup(ds):
    T.check(ds,'full')
    for path in (F.lockfile(ds),OUT/ds/'best.json',G.INDEX,OUT/ds/'formal.json'):
        C.check(C.load(path)['files'])
    assert C.load(F.lockfile(ds))['precision_flags']==T.P.flags()
    assert C.load(OUT/ds/'best.json')['lock']==C.sha(F.lockfile(ds))
def lock():
    deps=[Path(__file__),G.INDEX,Q/'同次前向核验.md',Path(G.__file__),Path(F.__file__),Path(R.__file__),Path(ST.__file__)]
    for ds in C.NAMES:
        setup(ds)
        deps.extend([F.lockfile(ds),OUT/ds/'best.json',OUT/ds/'formal.json'])
    C.lock(LOCK,deps,precision=T.P.flags(),seeds=C.SEEDS,roles=['best'],models=['student','full'],
        order=list(C.NAMES),posthoc=True,development=True)
def drift(cur,old):
    same=sum(np.array_equal(t,q) for t,q in zip(cur,old,strict=True))
    pairs=[(t,q) for t,q in zip(cur,old,strict=True) if t.shape==q.shape]
    v=np.abs(np.concatenate([t-q for t,q in pairs],0)) if pairs else np.zeros((0,6))
    return dict(frames=len(cur),same=same,identical=same==len(cur),different_row_counts=len(cur)-len(pairs),
                max_difference_at_equal_index=v.max(axis=0,initial=0.),old_total=sum(map(len,old)),current_total=sum(map(len,cur)))
@torch.inference_mode()
def capture(ds,s):
    p=WORK/ds/f's{s}.npz'
    assert not p.exists()
    origin=S.check_reference(ds,s,'best')
    path=A.P.checkpoint(ds,s,'flat','best')/'weights/best.pt'
    assert C.sha(path)==origin['sha256']
    net,_=F.load_checkpoint(path,device='cuda:0',fuse=True)
    net.float().eval().requires_grad_(False)
    heads={a:T.restore(ds,None,s,a) for a in M.TYPES}
    data={a:[] for a in ('student','full')}
    mods={a:[] for a in G.ARMS[1:]}
    anchors=[]
    for st in range(0,len(origin['frames']),8):
        x=A.V.tensor([A.get(ds,f['name']) for f in origin['frames'][st:st+8]],ds,'cuda:0')
        y=net(x)[0]
        data['student'].extend(H.nms(y.clone()))
        out=H.read_all(heads,y,x)
        data['full'].extend(H.nms(out['full'].clone()))
        local=heads['gain'].localize(y,x)
        ids,_,raw=local[:3]
        anchors.append(torch.cat((G.xyxy(raw),raw[...,4:]),-1).cpu().numpy())
        for a in mods:
            z=out[a].transpose(1,2).gather(1,ids.unsqueeze(-1).expand(-1,-1,4))
            mods[a].append(G.xyxy(z).cpu().numpy())
    stats={'pre':np.concatenate(anchors)}
    for a,seq in data.items():
        stats[a+'_n']=np.asarray(list(map(len,seq)),np.int32)
        stats[a]=np.concatenate(seq)
    C.save_np(p,**stats,**{a+'_loc':np.concatenate(seq) for a,seq in mods.items()})
    C.save(p.with_suffix('.json'),dict(dataset=ds,seed=s,sha=C.sha(p),lock=C.sha(LOCK),weight=C.sha(path)))
    print('captured',ds,s,flush=True)
def measure(ds):
    paths=[LOCK];runs=[];series={q:[] for q in ['student','full']};blocks=[]
    ref=C.readgz(R.ref(ds,'best','student',42))
    names=[t['name'] for t in ref['frames']]
    src,counts=ST.design(ref)
    for s in C.SEEDS:
        path=WORK/ds/f's{s}.npz'
        meta=path.with_suffix('.json')
        origin=S.check_reference(ds,s,'best')
        assert C.load(meta)==dict(dataset=ds,seed=s,sha=C.sha(path),lock=C.sha(LOCK),weight=origin['sha256'])
        paths.extend([path,meta])
        with np.load(path,allow_pickle=False) as z:v={k:z[k] for k in z.files}
        check={'seed':s};found=[]
        assert v['pre'].shape==(len(names),64,4+len(C.NAMES[ds]))
        for a in series:
            stored=R.ref(ds,'best',a,s) if a=='student' else R.target(RUN,ds,'best',s,a)
            old=S.as_rows(C.readgz(stored));paths.append(stored)
            assert v[a+'_n'].sum()==len(v[a])
            raw=list(np.split(v[a],np.cumsum(v[a+'_n'])[:-1]))
            check[a]=drift(raw,old)
            code=hashlib.sha256((C.sha(meta)+a).encode()).hexdigest()
            current=S.from_rows(origin,raw,code,'paired_'+a,origin['sha256'])
            assert ST.EF.identity(current)==ST.EF.identity(ref)
            u,_=ST.calculate(current,counts);series[a].append(u)
            if a=='student':
                for j,f in enumerate(current['frames']):
                    assert f['name']==names[j]
                    changes={q:v[q+'_loc'][j] for q in G.ARMS[1:]}
                    found.extend(G.measure(f,raw[j],v['pre'][j],changes,len(C.NAMES[ds])-1))
        blocks.append(found);runs.append(check)
        p=WORK/ds/f's{s}_objects.json'
        C.save(p,found);paths.append(p)
    paired=G.stats(blocks,names,bootstrap_counts(ref))
    cmp=ST.compare(ST.stack(series['full']),ST.stack(series['student']),src)
    official=C.load(OUT/ds/'best.json')['comparisons']['student']
    offset={k:{j:cmp[k][j]-official[k][j] for j in ('candidate','reference','value')} for k in ST.KEYS}
    ok=all(w[a]['identical'] for w in runs for a in series)
    C.save(Q/f'paired_{ds}.json',dict(dataset=ds,development_only=True,exact_replay=ok,archive_checks=runs,
            ap_difference=cmp,delta_from_archive=offset,fixed=paired,files=C.hashes(paths)))
    print(ds,'strict',ok,'slender',cmp['slender']['value'],'clip delta',paired['slender']['comparisons']['clip']['full_minus_control']['iou'],flush=True)
if __name__=='__main__':
    R.init();T.init()
    if sys.argv[1]=='lock':lock()
    else:
        assert sys.argv[1] in ('run','verify')
        C.check(C.load(LOCK)['files'])
        for ds in C.NAMES:
            setup(ds)
            if sys.argv[1]=='run':
                for s in C.SEEDS:
                    if not (WORK/ds/f's{s}.json').exists():capture(ds,s)
            measure(ds)

