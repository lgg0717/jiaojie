"""Descriptive support and equal-FP comparisons. No new model scores are computed."""
from scripts.steel_v3 import severstal_replay as R, severstal_masks as M
from scripts.steel_v3.severstal_summary import (Q,ROOT,SEEDS,ARMS,NAME,cache,read,sha,table,write,emit,relative)
from pathlib import Path
import numpy as np,sys
LABELS={'all':'全部','thin':'细长','wide':'横向细长','tall':'纵向细长',
        'no3':'非第 3 类细长','class3':'第 3 类细长','other':'非细长',
        'entire':'细长且窗内完整','entire_wide':'窗内横向细长','entire_tall':'窗内纵向细长'}
def masks(gt):
    wh=gt[:,3:5]-gt[:,1:3];thin=R.membership(gt)
    horizontal=wh[:,0]>wh[:,1]
    st=np.array([0,384,768,1088])
    entire=((gt[:,1,None]>=st)&(gt[:,3,None]<=st+512)).any(1)
    return np.stack([np.ones(len(thin),bool),thin,thin&horizontal,thin&~horizontal,
             thin&(gt[:,0]!=3),thin&(gt[:,0]==3),~thin,thin&entire,
             thin&entire&horizontal,thin&entire&~horizontal],axis=1)
def size_info(ds,gt,wh):
    z=gt[:,3:5]-gt[:,1:3]
    thin=R.membership(gt)
    ix=thin&((gt[:,0]!=5) if ds=='neu' else (gt[:,0]!=9) if ds=='gc10' else (gt[:,0]!=3))
    rows=[]
    for name,mask in [('thin',thin),('residual',ix)]:
        n=int(mask.sum());h=int((z[mask,0]>z[mask,1]).sum())
        p10,median,p90=np.percentile(wh[mask].min(1),[10,50,90])
        rows.append(dict(dataset=ds,group=name,n=n,horizontal=h,vertical=n-h,horizontal_pct=100*h/n,p10=p10,median=median,p90=p90))
    return rows
def reference(ds):
    folder=ROOT/f'runs/steel_v3/gain/{ds}/best/s42/full.json.gz'
    assert sha(folder)==read(Q.parent/'gain'/ds/'best.json')['files'][relative(folder)]
    frames=R.load(folder)['frames']
    a=np.array([q for t in frames for q in t['targets']])
    # xywh(original) -> xyxy for aspect membership
    gt=np.column_stack((a[:,0],a[:,1:3]-.5*a[:,3:],a[:,1:3]+.5*a[:,3:]))
    wh=np.array([np.array(b)[2:]-b[:2] for t in frames for b in t['truth']])
    rows=size_info(ds,gt,wh)
    assert [x['n'] for x in rows]==([64,30] if ds=='neu' else [66,23])
    return rows
def ranked_counts(pred,gt_indices,groups):
    # A prefix may end only between two unequal scores.
    order=np.argsort(-pred,kind='stable');p=pred[order];j=gt_indices[order];n=len(j)
    final=np.flatnonzero(np.r_[p[1:]!=p[:-1],True])+1
    fp=np.r_[0,np.cumsum(j<0)]
    limits=[('fixed',int((p>=.25).sum())),('stored',n)]
    for cap in [.10,.25,.50]:
        ok=final[fp[final]<=6666*cap+1.e-10]
        end=int(ok[-1]) if len(ok) else 0
        assert fp[end]<=6666*cap and (end in [0,n] or (end<n and p[end-1]>p[end]))
        limits.append((f'fp_{cap}',end))
    out=[]
    for rule,num in limits:
        targets=j[:num];positive=targets[targets>=0]
        assert len(positive)==len(np.unique(positive))
        got=groups[positive].sum(0)
        den=groups.sum(0)
        assert got[1]==got[2]+got[3]==got[4]+got[5]
        assert got[7]==got[8]+got[9] and got[0]+fp[num]==num
        for k,(name,ct,hit) in enumerate(zip(LABELS,den,got,strict=True)):
            out.append(dict(rule=rule,group=name,n=int(ct),hits=int(hit),recall=100*float(hit)/ct,
                        detections=num,global_fp=int(fp[num]),global_fp_per_image=float(fp[num])/6666))
    return out
def analyze(groups,mask,a,s):
    tag=f'{a}_s{s}'
    check=Q/'models'/('rle_'+tag+'.json')
    prev=read(check)
    assert sha(cache(a,s))==prev['sha256'] and sha(M.BOX)==prev['source_boxes']
    r=R.load(cache(a,s));pred=[];hits=[];offset=0
    for f,t in zip(r['frames'],read(M.P/'manifest.json')['files'],strict=True):
        assert f['name']==t['name']
        gt=np.asarray(groups[t['name']],np.float32)
        p=np.asarray(f['pred'],np.float32).reshape(-1,6)
        ov=R.overlap(gt[:,1:],p)
        frame=dict(scores=p[:,4],classes=np.zeros(len(p)),targets=np.zeros((len(gt),5)),ious=ov)
        j=R.match(frame,np.ones(len(gt),bool),[.5,.75])
        pred.append(p[:,4]);hits.append(np.where(j>=0,j+offset,-1));offset+=len(gt)
    assert offset==len(mask)
    rows=[]
    for t,j in zip([.5,.75],np.concatenate(hits).T,strict=True):
        for q in ranked_counts(np.concatenate(pred),j,mask):
            if q['rule']=='fixed' and t==.5:
                if q['group']=='all':assert q['hits']==prev['operating']['all_hits']
                if q['group']=='thin':assert q['hits']==prev['operating']['thin_hits_full_match']
            rows.append(dict(method=NAME[a],seed=s,iou=t,**q))
    write(Q/'strata'/(tag+'.json'),dict(script=sha(Path(__file__)),check=sha(check),design=sha(Q/'外部诊断补记.md'),rows=rows))
    print('strata',tag,flush=True)
def reduce(groups):
    rows=[];means=[]
    for a in ARMS:
        vs=[]
        for s in SEEDS:
            tag=f'{a}_s{s}'
            doc=read(Q/'strata'/(tag+'.json'))
            assert doc['script']==sha(Path(__file__)) and doc['check']==sha(Q/'models'/('rle_'+tag+'.json'))
            assert doc['design']==sha(Q/'外部诊断补记.md')
            rows+=doc['rows'];vs.append(doc['rows'])
        for u in zip(*vs,strict=True):
            item=dict(u[0],seed='mean')
            for k in ['n','group','rule','iou']:assert len({t[k] for t in u})==1
            for k in ['hits','recall','detections','global_fp','global_fp_per_image']:
                item[k]=float(np.mean([t[k] for t in u]))
            means.append(item)
    boxes=np.asarray([q for v in groups.values() for q in v])
    wh=(boxes[:,3:]-boxes[:,1:3])*[640/512,313/256]
    size=reference('neu')+reference('gc10')+size_info('severstal',boxes,wh)
    table(Q/'target_shapes.csv',size)
    table(Q/'external_strata.csv',rows+means)
    def rec(method,rule,key):
        return next(r for r in means if r['method']==method and r['rule']==rule and r['group']==key and r['iou']==.5)
    data=['# 外部方向组成与误报预算复核','','[时间线与诊断约定](外部诊断补记.md) · [各分组结果](external_strata.csv) · [尺寸统计](target_shapes.csv)',
          '','本项使用原始 CSV 的全量 8 连通区域框。三个编号分别计算后取均值。横向表示原图外接矩形的宽度大于高度。所谓方向只描述矩形，不能推测轧制方向。','',
          '|样本|细长框|横向|纵向|横向占比|短边 P10 / 中位数 / P90（输入像素）|','|---|---:|---:|---:|---:|---:|']
    for v in size:
        label=v['dataset'].upper()
        if v['group']=='residual':label+=' 去'+dict(neu='划痕',gc10='焊缝线',severstal='第 3 类')[v['dataset']]
        data.append(f"|{label}|{v['n']}|{v['horizontal']}|{v['vertical']}|{v['horizontal_pct']:.2f}%|{v['p10']:.1f} / {v['median']:.1f} / {v['p90']:.1f}|")
    data+=['','外部短边按每窗 512×256 映至 640×313 的净内容计算，跨窗者按未截断的原始尺寸名义缩放。三个数据源的类别编号没有对应关系。','',
          '## 先匹配全体再分组','','在所有标注上按置信度从高到低做一对一无类别匹配。此表 IoU 为 0.50，召回单位为 %。除 0.25 固定置信外，另列全体每张正图最多 0.25 误报的可达召回及已保存输出的上限。未将可达召回对应的分数用于部署。','',
          '|口径|模型|每正图误报|全部|细长|横向细长|纵向细长|细长去第 3 类|','|---|---|---:|---:|---:|---:|---:|---:|']
    for rule,name in [('fixed','固定 0.25'),('fp_0.25','每图 0.25'),('stored','存档下限')]:
        for a in NAME.values():
            row=rec(a,rule,'all')
            data.append(f"|{name}|{a}|{row['global_fp_per_image']:.3f}|"+'|'.join(f"{rec(a,rule,k)['recall']:.2f}" for k in ['all','thin','wide','tall','no3'])+'|')
    data+=['','外部标注的细长框以纵向为主，而 GC10 的焊缝线主要为横向。方向与类别、标注形态及采集条件耦合，本表不能单独识别造成精度下降的原因。固定阈值下的召回提升需要同时核查误报。无负图时，不应将每张正图误报解释为无缺陷钢材的报警率。','']
    emit(Q/'外部方向与误报.md','\n'.join(data).encode())
if __name__=='__main__':
    groups=read(M.BOX)
    assert sha(M.BOX)==read(Q/'masks.json')['rle_boxes']
    gt=np.array([x for f in read(M.P/'manifest.json')['files'] for x in groups[f['name']]])
    mask=masks(gt)
    assert mask.shape==(19958,len(LABELS)) and mask[:,1].sum()==8141
    for s in SEEDS:
        for a in ARMS:
            if not (Q/'models'/f'rle_{a}_s{s}.json').exists():continue
            if 'verify' in sys.argv or not (Q/'strata'/f'{a}_s{s}.json').exists():analyze(groups,mask,a,s)
    if all((Q/'strata'/f'{a}_s{s}.json').exists() for s in SEEDS for a in ARMS):reduce(groups)

