"""Trace paper tables to signed development scores, timing receipts and fitted heads."""
from scripts.steel_v3.severstal_summary import Q,ROOT,read,write,sha,relative,table,emit,SEEDS
from pathlib import Path
import csv,math,collections,statistics,sys
import numpy as np
G=Q.parent/'gain'; V=ROOT/'runs/steel_v3'; D=V/'gain'
CACHE={}
DATA=('neu','gc10')
LABEL={'r0':'R0','student':'S','full':'D3','unified':'U1'}
MAJOR={'neu':'scratches','gc10':'welding_line'}
MET=('all','slender','slender_without_dominant','other','all_without_dominant')
def ck(path,h=None):
    name=relative(path)
    if name not in CACHE:CACHE[name]=sha(path)
    if h is not None:assert h==CACHE[name],name
    return CACHE[name]
def checked(index):
    for name,h in index.items():ck(ROOT/name,h)
def doc(file):
    ck(file);q=read(file);checked(q.get('files',{}));return q
def raw(ds,table_name):
    p=G/ds/'tables'/(table_name+'.csv')
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def avg(rows,key):return float(np.mean([float(row[key]) for row in rows]))
def ids(ds,a):
    return (42,43,44,45,46) if ds=='neu' and a=='r0' else SEEDS
def close(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1.e-9)
def fit(ds):
    records=[]
    for k in [None,0,1,2]:
        stage='full' if k is None else f'hold{k}'
        for s in (SEEDS if k is None else [912+k]):
            for a in ('gain','direct','absolute','blind','exchange'):
                base=D/ds/stage/f's{s}'/a
                x=doc(base.with_suffix('.json'));ck(base.with_suffix('.npz'),x['sha'])
                assert (x['dataset'],x['seed'],x['exclude'],x['kind'])==(ds,s,k,a)
                assert x['detector_frozen'] and x['only_training'] and x['epochs']==len(x['history'])==24
                ck(G/'train_lock.json',x['lock']);q=x['sampling'];checked(q['files'])
                assert q['count']==q['real']+q['synthetic']
                for i,(e,lr,n,m,loss) in enumerate(x['history'],1):
                    assert e==i and n==q['count'] and m==math.ceil(n/768) and np.isfinite(loss) and lr>0
                with np.load(base.with_suffix('.npz'),allow_pickle=False) as z:
                    assert all(np.isfinite(z[t]).all() for t in z.files)
                    assert sum(z[t].size for t in z.files if t.startswith('fc.'))==49767
                    # gain_probe explicitly budgets a further 256 constant scalars.
                    assert sum(z[t].size for t in z.files)+256==54719
                records.append(dict(dataset=ds,stage=stage,seed=s,head=a,images=q['images'],real=q['real'],
                    synthetic=q['synthetic'],epochs=x['epochs'],updates=sum(w[3] for w in x['history']),
                    duration_s=x['seconds'],weights=x['sha']))
    return records
def hardware(ds):
    speed=doc(Q.parent/'devices/gain_speed_summary.json')
    accuracy=doc(Q.parent/'devices/gain'/ds/'accuracy.json')
    rows=[]
    for shape in ('square','original'):
        folder=V/f'hw_gain_{ds}_{shape}'
        h=doc(folder/'summary.json')
        assert h['timing']==speed['summaries'][folder.name]
        allruns=[]
        for seed in SEEDS:
            name=f'{ds}_{seed}.json';ck(folder/name,h['receipts'][name]);r=read(folder/name)
            assert r['seed']==seed and r['batch']==1 and r['fast'] and r['warmup']==24 and len(r['measurements'])==144
            assert [u['index'] for u in r['measurements']]==list(range(24,168))
            assert all(set(u['order'])==set(h['timing']) for u in r['measurements'])
            allruns.append(r)
        for engine,m in h['timing'].items():
            model,precision=engine.split('_')
            for block in ('front','post','total'):
                values=np.array([[k['timing'][engine][block] for k in r['measurements']] for r in allruns])
                assert (values>0).all()
                for k,vec in [('median',np.median(values,axis=1)),('p95',np.percentile(values,95,axis=1)),('mean',values.mean(1))]:
                    close(vec,[r['timing'][engine][block][k] for r in allruns])
                    close(np.median(vec),m[block][k])
            dev=accuracy['result'][model][f'{shape}_{precision}']['mean']
            rows.append(dict(dataset=ds,input=shape,precision=precision,arm=LABEL.get(model,'D3'),p50_ms=m['total']['median'],
                    p95_ms=m['total']['p95'],front_median_ms=m['front']['median'],post_median_ms=m['post']['median'],
                    peak_increment_bytes=h['peak_increment_bytes'][engine],all_AP=dev['all'],slender_AP=dev['slender'],residual_AP=dev['residual']))
    return rows
def totals(ds):
    p=G/ds
    cert=doc(p/'tables/receipts.json');checked(cert['generated']);checked(cert['source'])
    cfg=doc(p/'development_lock2.json');formal=doc(p/'formal.json');outer=doc(p/'screen.json')
    ck(p/'development_lock2.json',formal['lock']);ck(G/'train_lock.json',formal['train'])
    doc(p/'fixed_outer.json');doc(p/'supplement.json')
    if ds=='gc10':doc(p/'pre.json')
    assert formal['decision']['accepted'] and outer['advance']
    cost=formal['cost']
    sizes=[a+b for a,b in zip(cost['compact'],cost['extra'],strict=True)]
    close(cost['reduction'],100*(1-np.array(sizes)/cost['base']))
    assert min(cost['reduction'])>=25
    refs=raw(ds,'runs')
    matrix={};changes=[];attribution=[]
    for role in ['best','last']:
        d=doc(p/(role+'.json'));ck(p/'development_lock2.json',d['lock'])
        assert d['focus']=='full' and d['batch']==8 and d['fp32']
        assert len(d['sources'])=={'neu':144,'gc10':127}[ds]
        stats=matrix[role]={}
        for a,arm in d['reads'].items():
            expected=ids(ds,a)
            assert tuple(arm['seeds'])==expected
            vals=arm['scores'];stats[a]={k:float(np.mean(vals[k])) for k in MET}
            rows=sorted([x for x in refs if x['role']==role and x['method']==a],key=lambda q:int(q['seed']))
            assert tuple(int(x['seed']) for x in rows)==expected
            for src,col in zip(MET[:4],['all','slender','residual','other'],strict=True):
                close([float(x[col]) for x in rows],vals[src])
            close(vals['all'],arm['native_ap'])
            group=arm['mean']['groups']['slender'];n=group['n']
            major=group['classes'][MAJOR[ds]]
            total=sum(z['ap']*z['n'] for z in group['classes'].values() if z['n'])
            close(total/n,stats[a]['slender'])
            close((total-major['ap']*major['n'])/(n-major['n']),stats[a][MET[2]])
            stats[a].update(major_ap=major['ap'],n=n,n_major=major['n'],sdev=float(np.std(vals['slender'],ddof=1)))
        for a,block in d['comparisons'].items():
            for k in MET:
                y=block[k];close(y['candidate'],stats['full'][k]);close(y['reference'],stats[a][k])
                close(y['value'],stats['full'][k]-stats[a][k])
                assert y['valid_draws']>=4950
                changes.append(dict(dataset=ds,role=role,vs=a,metric=k,full=y['candidate'],reference=y['reference'],
                    diff=y['value'],lo=y['joint95'][0],hi=y['joint95'][1],source_low=y['source95'][0],source_high=y['source95'][1]))
        if role=='best':
            close(formal['decision']['r0_sd'],stats['r0']['sdev'])
            for a in ['r0','student']:
                y=d['comparisons'][a]
                assert y['slender']['value']>=stats['r0']['sdev'] and y['slender']['joint95'][0]>0
                assert y['all']['value']>=(0 if a=='r0' else -.5)
                if ds=='gc10' and a=='r0':assert y[MET[2]]['value']>0
        for a,b in [('full','r0'),('full','student'),('student','r0')]:
            portion=stats[a]['n_major']/stats[a]['n']
            major=portion*(stats[a]['major_ap']-stats[b]['major_ap'])
            remainder=(1-portion)*(stats[a][MET[2]]-stats[b][MET[2]])
            total=stats[a]['slender']-stats[b]['slender']
            close(major+remainder,total)
            attribution.append(dict(dataset=ds,role=role,left=LABEL[a],right=LABEL[b],group_ap_delta=total,
                         dominant=MAJOR[ds],major_component=major,residual_component=remainder,major_share_pct=100*major/total))
    train={a:{k:outer['scores'][a][k] for k in MET[:3]} for a in ['student','full']}
    return dict(matrix=matrix,train=train,charged=sizes,reference=cost['base'],reduction=cost['reduction']),changes,attribution
def operating(ds):
    lines=raw(ds,'working_points');out=[]
    parts=collections.defaultdict(list)
    for x in lines:
        if x['role']=='best' and x['method'] in LABEL:
            parts[x['method'],x['iou'],x['rule'],x['group']].append(x)
    for (a,iou,rule,grp),rows in sorted(parts.items()):
        assert sorted(int(x['seed']) for x in rows)==list(ids(ds,a))
        n=rows[0]['truth']
        for r in rows:
            assert n==r['truth']
            close(int(r['tp'])*100/int(n),float(r['recall']))
        out.append(dict(dataset=ds,method=LABEL[a],iou=iou,rule=rule,group=grp,truth=int(n),
            recall=avg(rows,'recall'),fp_per_image=avg(rows,'global_fp_per_image')))
    return out
def aspect(ds):
    lines=raw(ds,'aspect');out=[]
    parts=collections.defaultdict(list)
    for x in lines:
        if x['role']=='best' and x['method'] in LABEL:
            parts[x['method'],x['assignment'],x['cutoff'],x['group']].append(x)
    for (a,rule,cutoff,grp),rows in sorted(parts.items()):
        assert sorted(int(x['seed']) for x in rows)==list(ids(ds,a))
        out.append(dict(dataset=ds,method=LABEL[a],assignment=rule,cutoff=cutoff,group=grp,truth=rows[0]['n'],ap=avg(rows,'AP50_95')))
    return out
def main():
    ck(Path(__file__));doc(G/'train_lock.json');doc(G/'matched_lock.json');doc(G/'replay_lock4.json')
    prior=[]
    for name in ('replay_lock','replay_lock2','replay_lock3'):
        path=G/(name+'.json')
        ck(path);diff=[k for k,h in read(path)['files'].items() if sha(ROOT/k)!=h]
        prior.append(dict(file=relative(path),unmatched=diff))
    out={};heads=[];latency=[];diff=[];share=[];work=[];sens=[]
    for ds in DATA:
        print('audit',ds,flush=True)
        item,change,effect=totals(ds)
        diff+=change;share+=effect
        work+=operating(ds);sens+=aspect(ds)
        heads+=fit(ds);latency+=hardware(ds)
        h=[x for x in heads if x['dataset']==ds]
        assert len(h)==30
        item['time_s']=dict(total=sum(x['duration_s'] for x in h),
              deploy_head=sum(x['duration_s'] for x in h if x['head']=='gain' and x['stage']=='full'),
              outer_head=sum(x['duration_s'] for x in h if x['head']=='gain' and x['stage']!='full'))
        out[ds]=item
    for name,rows in [('dev_intervals',diff),('dev_training',heads),('dev_speed',latency),('dev_decomposition',share),
                     ('dev_operating',work),('dev_aspect',sens)]:table(Q/(name+'.csv'),rows)
    write(Q/'dev_audit.json',dict(data=out,omitted_superseded=prior,checked_files=CACHE))
    print(len(CACHE),'unique files',[(k,r['time_s']) for k,r in out.items()])
if __name__=='__main__':main()

