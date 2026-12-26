"""Train-only audit. No use of weights for inference, evaluation images or external data."""
from scripts.steel_v2 import common as C
from scripts import metrics as M,bootstrap as B
from scripts.steel_v3.severstal_summary import Q,ROOT,write,sha,emit,table,relative
from pathlib import Path
import numpy as np
ARMS=['teacher','student','full','direct','score']
TITLES=dict(teacher='R0',student='S',full='D3',direct='直接回归',score='仅调分')
KEYS=('all','slender','slender_without_dominant','other')
H=Q.parent/'gain'
E=C.R/'steel_v3/gain'
N=ROOT/'reports/contour_nested'
SOURCE=Q/'训练内来源核验约定.md'
files={}
def att(p,need=None):
    title=relative(p)
    if title not in files:files[title]=sha(p)
    if need is not None:assert files[title]==need,(p,need)
    return files[title]
def get(p):att(p);return C.load(p)
def check(t):
    for k,v in t.items():att(ROOT/k,v)
def close(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-9,rtol=0)
def model(ds,k,kind,part):
    folder=C.R/(f'cf_{ds}_fold{k}' if kind=='teacher' else f'nested_{ds}_{kind}{k}')
    meta=get(folder/'record.json');spl=get(folder/'membership.json')
    inner=kind=='inner'
    keys=set(part)
    out={n for n in part if part[n]['fold']==k}
    train=out if inner else keys-out
    assert sorted(train)==spl['train'] and sorted(keys-train)==spl['held']
    for field in (('pixels','cluster') if ds=='neu' else ('pixels','cluster','resized','coil')):
        assert not {part[n][field] for n in train}.intersection(part[n][field] for n in keys-train)
    assert meta['status']=='completed' and meta['epochs']==meta['spec']['epochs']==(60 if kind=='student' else 100)
    assert not meta['spec']['val'] and meta['spec']['seed']==(1912+k if inner else 912+k)
    att(folder/'weights/last.pt',meta['last'])
    return dict(dataset=ds,role=kind,fold=k,seed=meta['spec']['seed'],train=len(train),held=len(keys-train),
                epochs=meta['epochs'],steps=meta['updates'],reported_seconds=meta['seconds'],weight=meta['last'])
def sources(names,part,key):
    rng=np.random.default_rng(20261223)
    ix=np.rint(np.linspace(0,5000,41)).astype(int)
    u=np.ones((len(ix),len(names)))
    seen=set();sizes=[]
    for k in range(3):
        pos=np.array([i for i,n in enumerate(names) if part[n]['fold']==k])
        values,idx=np.unique([part[names[i]][key] for i in pos],return_inverse=True)
        assert not seen.intersection(values);seen.update(values)
        n=len(values);sizes.append(n)
        mat=rng.integers(n,size=(5000,n))
        u[1:,pos]=np.stack([np.bincount(mat[j-1],minlength=n)[idx] for j in ix[1:]])
    return ix,u,sizes
def summary(r):
    z={}
    for group in ('all','slender','other'):
        u,_=M.group_metrics(r,group)
        z[group]=100*u['macro_ap' if group=='all' else 'weighted_ap'];z['n_'+group]=u['n']
        if group=='slender':
            z['slender_without_dominant']=100*u['without_dominant']
            z['n_rest']=u['n']-u['classes'][r['names'][-1]]['n']
    pos=fp=n=0;subjects=set();images=0
    major=len(r['names'])-1
    for f in r['frames']:
        g=M.groups(f)
        a=M.match(f,g['all'],[.5])[:,0]
        seen=a[f['scores']>=.25]
        fp+=int((seen<0).sum())
        hit=set(seen[seen>=0].tolist())
        want=set(j for j,c in enumerate(f['targets']) if g['slender'][j] and c[0]!=major)
        if want:images+=1;subjects.add(f['source'])
        n+=len(want);pos+=len(want&hit)
    assert n==z['n_rest']
    return dict(**z,images=len(r['frames']),rest_images=images,rest_source_ids=len(subjects),
              rest_hits=pos,rest_recall=100*pos/n,all_fp=fp,all_fp_per_image=fp/len(r['frames']))
def verify_curve(r,value,ix,w):
    pieces=[]
    for group in ('all','slender','other'):
        cnt,idx,c,conf,status=M.pool(r,group)
        amounts=w@cnt.astype(float)
        raw=np.zeros_like(amounts)
        for j in range(len(r['names'])):
            key=c==j
            for flag in status[key].T:
                ok=flag!=-2
                raw[:,j]+=B.resample_ap(flag[ok]>=0,idx[key][ok],amounts[:,j],w)
        raw/=status.shape[1]
        weights=(amounts>0) if group=='all' else amounts
        data=100*np.sum(weights*raw,axis=1)/np.sum(weights,axis=1)
        close(data,value[group][ix])
        if group=='slender':
            close(100*np.sum((weights*raw)[:,:-1],1)/np.sum(weights[:,:-1],1),value[KEYS[2]][ix])
            for cls,nn in enumerate(cnt.sum(0)):
                if not nn:continue
                pieces.append(dict(klass=r['names'][cls],n=int(nn),ap=100*float(raw[0,cls]),
                      share_residual=0. if cls==len(r['names'])-1 else float(nn)/cnt[:,:-1].sum()))
    return pieces
def audit(ds):
    origin=get(N/ds/'results.json'); sc=get(H/ds/'screen.json')
    assert sc['training_only'] and origin['training_only'] and origin['reps']==5000 and origin['source_bootstrap_seed']==20261223
    att(H/'train_lock.json',sc['lock']);check(sc['files'])
    folder=E/ds/'outer'
    part=get(C.FOLDS[ds])['images'];names=sorted(part)
    key='cluster' if ds=='neu' else 'coil'
    ix,w,sizes=sources(names,part,key)
    assert sizes==sc['source_sizes']==origin['units_by_fold'] and sum(sizes)==(1293 if ds=='neu' else 433)
    training=[model(ds,k,kind,part) for kind in ('teacher','student','inner') for k in range(3)]
    wt={(x['role'],x['fold']):x['weight'] for x in training}
    runs={a:[] for a in ARMS}
    for k in range(3):
        ns,obs,p=C.training_obs(ds,k)
        att(p)
        assert get(p.parent/f'fold{k}.json')['weight']==wt['teacher',k]
        ss,raw,u=C.training_obs(ds,k,'student')
        assert ss==ns and get(u.parent/'receipt.json')['model']==wt['student',k]
        att(u)
        assert ns==[n for n in names if part[n]['fold']==k]
        expected=set();used=[]
        for j in range(3):
            if j==k:continue
            h=3-j-k
            inp=C.R/f'contour_nested_candidates/{ds}/inner{h}_on{j}'
            rec=get(inp/'receipt.json')
            assert rec['mode']=='inner' and rec['model']==wt['inner',h] and (rec['source'],rec['target'])==(h,j)
            assert rec['images']==[n for n in names if part[n]['fold']==j]
            used.extend(rec['images'])
            for file in [inp/'original.npz',inp/'receipt.json']:expected.add(relative(file))
            att(inp/'original.npz',rec['files']['original'])
        assert sorted(used+ns)==names
        for a in ('gain','direct'):
            fit=get(E/ds/f'hold{k}'/f's{912+k}'/(a+'.json'))
            assert fit['exclude']==k and fit['sampling']['images']==len(used)
            assert set(fit['sampling']['files'])==expected
            check(fit['sampling']['files'])
        targets=C.labels(ds,ns)
        for f in targets:
            f['source']=part[f['name']][key]
            att(ROOT/f"data/{ds}/labels/train"/(f['name'][:-4]+'.txt'))
        for a in ARMS:
            if a=='teacher':
                rows=[q[:n] for q,n in zip(obs['native'],obs['count'],strict=True)]
            else:
                with np.load(folder/f'{a}_{k}.npz',allow_pickle=False) as z:
                    assert z['names'].tolist()==ns and z['n'].sum()==len(z['rows'])
                    rows=list(np.split(z['rows'],np.cumsum(z['n'])[:-1]))
                if a=='student':
                    for b,x,count in zip(rows,raw['native'],raw['count'],strict=True):np.testing.assert_array_equal(b,x[:count])
            runs[a].append(C.record(ds,targets,rows))
    f=N/ds/'curves.npz';att(f,origin['curves'])
    with np.load(f,allow_pickle=False) as z:
        curves={'teacher':{key:z['teacher_'+key] for key in KEYS}}
        for a in ARMS[1:]:
            with np.load(folder/(a+'_curves.npz'),allow_pickle=False) as t:curves[a]={key:t[key] for key in KEYS}
        for key in KEYS:close(curves['student'][key],z['off_'+key])
    rows=[];pieces=[];effect=[];result={}
    for a in ARMS:
        for j,sub in enumerate(runs[a]):
            item=summary(sub)
            if a!='teacher':
                old=sc['folds'][a][j]
                close([item[q] for q in KEYS[:3]],[old['all'],old['slender'],old['residual']])
            rows.append(dict(dataset=ds,method=a,fold=str(j),sources=sizes[j],**item))
        r=dict(sub,frames=sorted([x for t in runs[a] for x in t['frames']],key=lambda f:f['name']))
        assert [f['name'] for f in r['frames']]==names
        item=summary(r)
        assert item['n_all']==(3018 if ds=='neu' else 2848)
        for key in KEYS:close(item[key],curves[a][key][0])
        byclass=verify_curve(r,curves[a],ix,w)
        close(sum(x['ap']*x['share_residual'] for x in byclass),item[KEYS[2]])
        pieces.extend(dict(dataset=ds,method=a,**q) for q in byclass)
        result[a]=item
        rows.append(dict(dataset=ds,method=a,fold='pooled',sources=sum(sizes),**item))
        print(ds,a,round(item[KEYS[2]],4),item['rest_hits'],item['n_rest'],flush=True)
    for a in ARMS:
        if a=='full':continue
        for key in KEYS:
            v=curves['full'][key]-curves[a][key]
            assert len(v)==5001 and np.isfinite(v).all()
            lo,hi=np.percentile(v[1:],[2.5,97.5])
            if a!='teacher':
                old=sc['comparisons'][a][key]
                close([v[0],lo,hi],[old['delta'],*old['source95']])
            effect.append(dict(dataset=ds,control=a,metric=key,change=v[0],low=lo,high=hi))
    return result,rows,pieces,effect,training
def main():
    C.guard()
    for p in [Path(__file__),SOURCE,Path(C.__file__),Path(M.__file__),Path(B.__file__)]:att(p)
    results={};rows=[];classes=[];effects=[];cost=[]
    for ds in C.NAMES:
        result,x,y,z,w=audit(ds)
        results[ds]=result;rows+=x;classes+=y;effects+=z;cost+=w
    table(Q/'outer_groups.csv',rows);table(Q/'outer_classes.csv',classes)
    table(Q/'outer_effects.csv',effects);table(Q/'outer_cost.csv',cost)
    write(Q/'outer_audit.json',dict(pooled=results,files=files,checked_curve_positions=41,replicates=5000,training_only=True))
    lines=['# 训练内三折的来源核验','',
        '[复核口径](训练内来源核验约定.md) · [每折与合并](outer_groups.csv) · [分类明细](outer_classes.csv) · [区间](outer_effects.csv) · [检测器成本](outer_cost.csv) · [收据](outer_audit.json)','',
        '下列图像来自训练分区，用于开发筛查。对每个目标，作出预测的检测器及局部头均排除了该目标所在的外层折。NEU 以图像分组，GC10 以卷材分组。学生与原版使用另外两折，局部头从另外两折相互检测的候选和标注学习。不同折之间的训练样本会重用。每个外层折只有一套权重，故本表不能当作三个独立种子或最终独立测试。','',
        '采用原始未翻转输出，先合并图像再计算 AP，各数值均为百分数。工作点为置信度 0.25、IoU 0.50，先做全部目标同类一对一匹配，随后只统计去主导类细长框的命中。误报以全体预测为准。NEU 去划痕，GC10 去焊缝线。','']
    for ds in C.NAMES:
        v=results[ds];u=v['full']
        lines += ['## '+ds.upper(),'',
          f"共 {u['images']} 张图，{u['n_all']} 个标注，{u['n_slender']} 个细长框。去主导类后 {u['n_rest']} 个细长框来自 {u['rest_images']} 张图、{u['rest_source_ids']} 个来源。",'',
          '|方法|细长 AP|全类 mAP|去主导细长 AP|去主导细长命中|整图平均误报|','|---|---:|---:|---:|---:|---:|']
        for a,t in v.items():
            lines.append(f"|{TITLES[a]}|{t['slender']:.3f}|{t['all']:.3f}|{t[KEYS[2]]:.3f}|{t['rest_hits']} / {t['n_rest']}|{t['all_fp_per_image']:.3f}|")
        lines+=['','|D3 减对照|细长差值 [95%]|去主导细长差值 [95%]|全类差值 [95%]|','|---|---:|---:|---:|']
        for a in ('teacher','student','direct','score'):
            rc=[]
            for key in (KEYS[1],KEYS[2],KEYS[0]):
                e=next(t for t in effects if t['dataset']==ds and t['control']==a and t['metric']==key)
                rc.append(f"{e['change']:+.3f} [{e['low']:+.3f}, {e['high']:+.3f}]")
            lines.append('|'+TITLES[a]+'|'+'|'.join(rc)+'|')
        lines+=['']
    lines+=['## 实验代价和解释','',
        '在每折内以图像组或卷材为单位同步重采 5,000 次，区间只反映来源组成的波动。原嵌套研究与 D3 的学生曲线逐项一致。对五种方法均复核所有观察点并独立重算含观察值在内的 41 个抽样位置。多次方法筛选、分折选择与重新训练产生的变异未计入。','',
        f"本次核到了 {len(cost)} 条折内检测器训练记录，合计 {sum(x['epochs'] for x in cost):,} 轮，记录计时合计 {sum(x['reported_seconds'] for x in cost)/3600:.2f} 小时。含每库三个外层原版、三个轻量学生和三个内层检测器。这些是历史复用的研发成本，没有在外部数据上训练。还需另计正式原版、正式学生和局部头等开销。",'']
    emit(Q/'训练内来源核验.md','\n'.join(lines).encode())
if __name__=='__main__':main()

