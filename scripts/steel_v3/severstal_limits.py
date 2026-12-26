"""Post-hoc attribution of localization failures from existing detections only."""
from scripts.steel_v3.severstal_summary import *
import collections
def allpoints(status,n):
    y=status[status!=-2]>=0
    p=np.cumsum(y)/np.arange(1,len(y)+1)
    return float(np.maximum.accumulate(p[::-1])[::-1][y].sum()/n*100)
def run(a,s,groups):
    tag=f'{a}_s{s}'
    path=Q/'models'/('rle_'+tag+'.json')
    r=read(path);assert r['sha256']==sha(cache(a,s)) and r['source_boxes']==sha(M.BOX)
    pred=R.load(cache(a,s))
    assert len(pred['frames'])==len(groups)==6666
    cnt=collections.defaultdict(lambda:np.zeros(7,dtype=np.int64))
    order=[];flags=[];max_geometric=0.
    windows=np.asarray([0,384,768,1088])
    for frame in pred['frames']:
        gt=np.asarray(groups[frame['name']],np.float32)
        w=gt[:,3]-gt[:,1];thin=R.membership(gt)
        cover=np.minimum(gt[:,3,None],windows+512)-np.maximum(gt[:,1,None],windows)
        cap=cover.max(1)/w
        pr=np.asarray(frame['pred'],np.float32).reshape(-1,6)
        if len(pr):
            valid=(pr[:,0,None]>=windows-.001)&(pr[:,2,None]<=windows+512+.001)
            assert valid.any(1).all(),frame['name']
        ov=R.overlap(gt[:,1:],pr)
        mx=ov.max(axis=1,initial=0.)
        max_geometric=max(max_geometric,float((mx-cap).max(initial=0.)))
        assert (mx<=cap+1.e-5).all()
        status=R.marks(gt,pr,ov)
        order.append(pr[:,4]);flags.append(status)
        a0=status[0]
        def ok(j,min_score):
            return np.isin(np.arange(len(gt)),a0[pr[:,4]>=min_score,j])
        v=np.column_stack([np.ones(len(gt),dtype=int),mx>=.5,mx>=.75,ok(0,0),ok(5,0),ok(0,.25),ok(5,.25)])
        assert (v[:,1]>=v[:,3]).all() and (v[:,3]>=v[:,5]).all()
        for k,ix in dict(all=w>0,slender=thin,other=~thin,
                entire=thin&(cap==1),cut_achievable=thin&(cap<1)&(cap>=.5),cut_impossible=thin&(cap<.5)).items():
            cnt[k]+=v[ix].sum(0)
    assert np.array_equal(cnt['slender']+cnt['other'],cnt['all'])
    assert np.array_equal(cnt['entire']+cnt['cut_achievable']+cnt['cut_impossible'],cnt['slender'])
    assert cnt['cut_impossible'][0]==182 and cnt['cut_impossible'][1]==0
    assert cnt['all'][5]==r['operating']['all_hits'] and cnt['slender'][5]==r['operating']['thin_hits_full_match']
    idx=np.argsort(-np.concatenate(order),kind='stable')
    ap={}
    for i,item in enumerate(zip(*flags)):
        val=np.concatenate(item)[idx].T
        den=int(cnt['all' if i==0 else 'slender'][0])
        ap[['all','slender','slender_ignore'][i]]=float(np.mean([allpoints(t,den) for t in val]))
        if i<2:
            k=KEYS[i];b=np.mean([R.original(t>=0,den) for t in val])*100
            assert abs(b-r['points'][k]['ap'])<1.e-10
    ret=dict(counts={k:v.tolist() for k,v in cnt.items()},allpoints=ap,largest_excess=max_geometric,
             script=sha(Path(__file__)),input=sha(path),predictions=r['sha256'],design=sha(Q/'补充诊断设计.md'))
    write(Q/'limits'/(tag+'.json'),ret)
    print(tag,ap,flush=True)
def combine():
    header=['coverage50','coverage75','recall50','recall75','recall25_50','recall25_75']
    rows=[];area=[];out={}
    for a in ARMS:
        runs=[]
        for s in SEEDS:
            tag=f'{a}_s{s}'
            r=read(Q/'limits'/(tag+'.json'))
            assert r['script']==sha(Path(__file__)) and r['input']==sha(Q/'models'/('rle_'+tag+'.json'))
            assert r['predictions']==sha(cache(a,s)) and r['design']==sha(Q/'补充诊断设计.md')
            runs.append(r)
        for seed,r in zip([*SEEDS,'mean'],runs+[None]):
            active=runs if r is None else [r]
            vals={k:float(np.mean([x['allpoints'][k] for x in active])) for k in runs[0]['allpoints']}
            area.append(dict(method=NAME[a],seed=seed,**vals))
            counts={}
            for key in ('all','slender','other','entire','cut_achievable','cut_impossible'):
                val=np.array([x['counts'][key] for x in active])
                assert (val[:,0]==val[0,0]).all()
                n=int(val[0,0])
                counts[key]=dict(n=n,**dict(zip(header,(100*val[:,1:].mean(0)/n).tolist(),strict=True)))
                rows.append(dict(method=NAME[a],seed=seed,group=key,**counts[key]))
            if r is None:out[a]=dict(rates=counts,allpoints=vals)
    table(Q/'coverage.csv',rows);table(Q/'allpoints.csv',area)
    write(Q/'limits_summary.json',out)
    t=['# 窗口覆盖和低召回诊断','','[补充设计](补充诊断设计.md) · [逐次统计](coverage.csv) · [全点积分](allpoints.csv)','',
       '只在 CSV 恢复的 19,958 个区域框上复算。覆盖率允许同一输出覆盖多个标注，不管分数排序。召回按全体一对一分配。表中均为三次均值，单位为 %。较宽松的覆盖率仍低时，仅改变分数排序不足以覆盖漏掉的区域。','','|分组|框数|方法|覆盖 50|覆盖 75|召回 50|召回 75|0.25 召回 50|0.25 召回 75|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for key,title in zip(('all','slender','other','entire','cut_achievable','cut_impossible'),('全体','细长','非细长','细长·可完整容纳','细长·截断但可到 0.50','细长·不能到 0.50')):
        for a in ARMS:
            vals=out[a]['rates'][key]
            t.append(f"|{title}|{vals['n']}|{NAME[a]}|"+'|'.join(f'{vals[k]:.2f}' for k in header)+'|')
    t+=['','覆盖与前两列召回使用已保存的全部输出（下限 0.001）。这里没有使用 NMS 前的原始位置。几何可达率只说明单窗理论上能容纳的最大重叠，不保证网络能找到缺陷。','',
         '## 全点积分敏感性','','按精度包络和每次新增召回的面积积分，未覆盖部分取零。保留原外部主表，不把附表用作选择模型的依据。','',
         '|方法|全体 AP50–95|细长 AP50–95|细长 AP50–95，忽略组外匹配|','|---|---:|---:|---:|']
    for a in ARMS:
        t.append('|'+NAME[a]+'|'+'|'.join(fmt(out[a]['allpoints'][k]) for k in ('all','slender','slender_ignore'))+'|')
    emit(Q/'覆盖与积分.md',('\n'.join(t)+'\n').encode())
if __name__=='__main__':
    groups=read(M.BOX)
    assert sha(M.BOX)==read(Q/'masks.json')['rle_boxes']
    for s in SEEDS:
        for a in ARMS:
            if not (Q/'models'/f'rle_{a}_s{s}.json').exists():continue
            if 'verify' in sys.argv or not (Q/'limits'/f'{a}_s{s}.json').exists():run(a,s,groups)
    if all((Q/'limits'/f'{a}_s{s}.json').exists() for s in SEEDS for a in ARMS):combine()

