"""Retain all external images; synchronize resampling within image-similarity components."""
from scripts.steel_v3 import severstal_replay as R,severstal_summary as S,severstal_masks as M
from scripts.steel_v3.severstal_summary import Q,P,ROOT,ARMS,SEEDS,KEYS,N,read,write,sha,table,emit,relative,NAME,span,signed
from pathlib import Path
import numpy as np,hashlib,sys
D=R.WORK/'cluster'
META=Q/'cluster'
def weights():
    info=read(Q/'near.json');R.checkfiles(info['files'])
    unit=np.array(info['group'],np.int32);n=info['summary']['groups']
    assert len(unit)==6666 and unit.min()==0 and unit.max()+1==n and len(np.unique(unit))==n
    rng=np.random.default_rng(20261227)
    w=np.ones((N+1,len(unit)),np.uint16)
    for j in range(1,N+1):
        items=rng.integers(n,size=n)
        freq=np.bincount(items,minlength=n)
        w[j]=freq[unit]
        assert freq.sum()==n and np.max(freq)<65536
    return w
def tag(source,a,s):return source+'_'+a+'_s'+str(s)
def checkpoint(src,a,s):
    return Q/'models'/(('rle_' if src=='rle' else '')+a+'_s'+str(s)+'.json')
def measure(a,s,source,w,h,fn):
    key=tag(source,a,s)
    ref=checkpoint(source,a,s)
    info=read(ref)
    assert info['sha256']==sha(R.cache(a,s))
    gt=read(M.BOX) if source=='rle' else None
    counts=[];sizes=[];scores=[];matches=[]
    old=R.load(R.cache(a,s))['frames']
    for q,m in zip(old,read(P/'manifest.json')['files'],strict=True):
        assert q['name']==m['name']
        b=np.array(q['gt'] if gt is None else gt[q['name']],np.float32)
        p=np.array(q['pred'],np.float32).reshape(-1,6)
        counts.append([len(b),int(R.membership(b).sum())])
        sizes.append(len(p));scores.append(p[:,4])
        matches.append(R.marks(b,p,R.overlap(b[:,1:],p))[:2])
    del old
    counts=np.array(counts,np.int32)
    order=np.argsort(-np.concatenate(scores),kind='stable')
    ids=np.repeat(np.arange(len(sizes)),sizes)[order]
    yy=[];gap=0
    for j,name in enumerate(KEYS[:2]):
        y=np.concatenate([v[j] for v in matches])[order].T
        encoded=np.where(y>=0,1,y).astype('i1')
        mat=fn(w,counts[:,j],ids,encoded,False)
        r=info['points'][name];assert int(counts[:,j].sum())==r['n']
        np.testing.assert_allclose(mat[0]*100,r['by_threshold'],rtol=0,atol=1.e-10)
        for u in (0,1,2):
            for i,v in enumerate(encoded):
                val=R.original(np.repeat(v,w[u,ids])>=0,w[u]@counts[:,j])
                gap=max(gap,abs(mat[u,i]-val))
        yy.append(100*mat.mean(1))
    r=np.stack(yy)
    assert gap<1.e-11 and r.shape==(2,5001)
    p=D/(key+'.npz')
    if p.exists():
        with np.load(p,allow_pickle=False) as f:np.testing.assert_array_equal(f['ap'],r)
    else:
        with p.open('xb') as f:np.savez_compressed(f,ap=r)
    write(META/(key+'.json'),dict(cache=sha(p),reader=sha(Path(__file__)),kernel=sha(R.CPP),
        analysis=sha(ref),draws=h,graph=sha(Q/'near.json'),max_err=gap,file=sha(R.cache(a,s))))
    print(key,'grouped AP verified',round(gap,15),flush=True)
def finish(h):
    origins=read(Q/'summary.json')['tables']
    obs=[];result={};draw=S.boot();ix=[]
    nn=read(Q/'near.json')['summary']
    md=['# 外部近重复对区间的影响','',
        '[观察与补查设计](近重复与抽样单元.md) · [全部近重复边](near_pairs.csv) · [图像所属组](near_groups.csv) · [汇总与区间](external_grouped.csv)','',
        f"外部 {nn['images']:,} 张正图的文件与解码像素没有完全重复项。枚举 {nn['examined']:,} 个无序图对，以 16 × 8 分块均值差的下界初筛，{nn['checked_exactly']:,} 对需要进一步比较。原图完整对齐的灰度均方根差不超过 2 的图对有 {nn['edges']:,} 对，其中 {nn['pointwise_le2']:,} 对的任意像素绝对差均不超过 2。按掩膜重建的外接框集合不同的有 {nn['different_annotation']:,} 对，框数量也不同的有 {nn['different_count']:,} 对。",'',
        f"把满足条件的图对连成 {nn['nontrivial']:,} 个多图组，共涉及 {nn['grouped_images']:,} 张图，最大组 {nn['maximum_size']} 张。计入单图组后共有 {nn['groups']:,} 个抽样单元。所有 6,666 张图和各自标注仍保留，观察值与主表逐项相同。每次按组有放回抽取，并另做两侧独立编号抽样。",'',
        '下列为两种标注的原积分差值，单位为百分点。表中后两列使用相似图组抽样。','',
        '|标注|比较|指标|均值差|原图联合 95%|图组 95%|图组与编号联合 95%|','|---|---|---|---:|---:|---:|---:|']
    files=[Path(__file__),Path(S.__file__),Path(R.__file__),Q/'near.json',Q/'summary.json',R.CPP]
    for source in ('mirror','rle'):
        result[source]={};box={}
        for a in ARMS:
            series=[]
            for s in SEEDS:
                key=tag(source,a,s)
                p=META/(key+'.json')
                data=read(p);z=D/(key+'.npz')
                files.extend([p,z])
                ref=checkpoint(source,a,s)
                assert data['draws']==h and data['kernel']==sha(R.CPP) and data['cache']==sha(z)
                assert data['reader']==sha(Path(__file__)) and data['analysis']==sha(ref) and data['graph']==sha(Q/'near.json')
                assert data['file']==sha(R.cache(a,s)) and data['max_err']<1.e-11
                with np.load(z,allow_pickle=False) as w:series.append(w['ap'])
            box[a]=np.stack(series)
        for a,b in S.PAIRS:
            label=NAME[a]+'-'+NAME[b]
            result[source][label]={}
            for j,key in enumerate(KEYS[:2]):
                original=origins[source]['contrasts'][label][key]
                z=S.contrast(box[a][:,j],box[b][:,j],draw[a],draw[b])
                assert abs(z['difference']-original['difference'])<1.e-10
                np.testing.assert_allclose(z['per_seed'],original['per_seed'],atol=1.e-10,rtol=0)
                result[source][label][key]=z
                same=z['finding']==original['finding'];ix.append(same)
                obs.append(dict(source=source,comparison=label,metric=key,difference=z['difference'],
                    lower=z['image95'][0],upper=z['image95'][1],joint_low=z['joint95'][0],joint_high=z['joint95'][1],
                    primary_joint_low=original['joint95'][0],primary_joint_high=original['joint95'][1],
                    primary_finding=original['finding'],alternative_finding=z['finding'],unchanged=same))
                if a=='gain':md.append('|'+'|'.join(['镜像' if source=='mirror' else '掩膜',label,'全体' if j==0 else '细长',signed(z['difference']),span(original['joint95']),span(z['image95']),span(z['joint95'])])+'|')
    md.extend(['',f"全部 {len(ix)} 个比较中有 {sum(ix)} 个的区间方向判断与按原图重采一致。此处“方向判断”按是否两种区间同时排除零判定。图组是计算近似，不是卷材。该设计在看到相似图及部分评分后补充，不能排除平移、裁切、亮度和来源未知引起的其他相关性，仍不能把图组数量当成独立钢卷数。",''])
    table(Q/'external_grouped.csv',obs);emit(Q/'近重复与区间.md','\n'.join(md).encode())
    write(Q/'grouped.json',dict(files={relative(p):sha(p) for p in files},grouped=result,draws=h,replicates=5000,seed=20261227,same=sum(ix),comparisons=len(ix)))
    print('component summary',sum(ix),len(ix))
if __name__=='__main__':
    w=weights();h=hashlib.sha256(w).hexdigest();fn=R.kernel()
    D.mkdir(exist_ok=True);META.mkdir(exist_ok=True)
    for s in SEEDS:
        for a in ARMS:
            for source in ('mirror','rle'):
                if not checkpoint(source,a,s).exists():continue
                if (META/(tag(source,a,s)+'.json')).exists() and 'verify' not in sys.argv:continue
                measure(a,s,source,w,h,fn)
    if (Q/'summary.json').exists():finish(h)

