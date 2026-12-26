"""Paired external contrasts from frozen detections. No model or image access."""
from scripts.steel_v3 import severstal_replay as R, severstal_masks as M
from scripts.steel_v3.severstal_replay import (read,write,ROOT,P,Q,SEEDS,ARMS,KEYS,N,WORK,sha,cache,checkfiles)
from pathlib import Path
import numpy as np
import csv,io,sys,hashlib
LABELS={'mirror':'镜像标注','rle':'CSV 掩膜框'}
TITLE={'all':'全体','slender':'细长','all_project':'全体·项目积分','slender_project':'细长·项目积分并忽略组外匹配'}
NAME={'r0':'R0','student':'S','gain':'D3'}
PAIRS=(('gain','r0'),('gain','student'),('student','r0'))
OP=('detections','all_hits','thin_hits','thin_hits_full_match','fp','fp_per_positive_image','precision','recall','slender_recall','slender_all_first')
def relative(path):return path.resolve().relative_to(ROOT).as_posix()
def emit(path,content):
    if not path.exists():
        with path.open('xb') as f:f.write(content)
    assert path.read_bytes()==content,path
def table(path,rows):
    s=io.StringIO(newline='')
    t=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    t.writeheader();t.writerows(rows)
    emit(path,s.getvalue().encode('utf-8-sig'))
def boot():
    rng=np.random.default_rng(20261226)
    return {a:rng.integers(0,3,(N,3)) for a in ARMS}
def check(a,s,label):
    tag=('rle_' if label=='rle' else '')+f'{a}_s{s}'
    p=Q/'models'/(tag+'.json');z=WORK/(tag+'.npz')
    m=read(p)
    assert m['arm']==a and m['seed']==s and m['frames']==6666
    assert m['curves']==sha(z) and m['sha256']==sha(cache(a,s))
    assert m['cpp']==sha(R.CPP) and m['max_check_error']<1e-11
    assert m['script']==sha(Path((M if label=='rle' else R).__file__))
    if label=='rle':
        assert m['source_boxes']==sha(M.BOX) and m['replay']==sha(Path(R.__file__))
    else:
        assert m['thin_by_rounded_pixels']['count']==7615
    with np.load(z,allow_pickle=False) as rec:
        curves=np.stack([rec[k] for k in KEYS])
        assert curves.shape==(4,N+1) and np.isfinite(curves).all()
        if label=='mirror':
            stats=rec['stats']; counts=stats[:,:2];op=stats[:,3:7];pred=stats[:,-1]
        else:
            stats=rec['num'];counts=stats[:,:2];op=rec['op'];pred=stats[:,-1]
    assert len(counts)==len(op)==6666 and (counts[:,0]>0).all()
    assert (pred>=op[:,0]).all() and m['total_pred']==int(pred.sum())
    h=m['operating']
    assert np.array_equal(op.sum(0),[h[k] for k in OP[:4]])
    assert h['conf']==.25 and h['fp']==h['detections']-h['all_hits']
    assert np.array_equal(counts.sum(0),[18495,7611] if label=='mirror' else [19958,8141])
    for j,k in enumerate(KEYS):
        v=m['points'][k]
        assert abs(v['ap']-curves[j,0])<1e-11 and v['n']==int(counts[:,j%2].sum())
        assert abs(v['ap']-np.mean(v['by_threshold']))<1e-11
    return m,curves,counts,pred,op[:,0],[p,z,cache(a,s)]
def ci(x):
    assert x.shape==(N,) and np.isfinite(x).all()
    return np.percentile(x,[2.5,97.5]).tolist()
def contrast(x,y,ix,iy):
    d=x[:,0]-y[:,0]
    b=x[:,1:].mean(0)-y[:,1:].mean(0)
    t=np.arange(1,N+1)[:,None]
    j=x[ix,t].mean(1)-y[iy,t].mean(1)
    assert np.allclose(j[:15],[(x[u,i+1]-y[v,i+1]).mean() for i,(u,v) in enumerate(zip(ix[:15],iy[:15]))])
    g,h=ci(b),ci(j)
    return dict(difference=float(d.mean()),per_seed=d.tolist(),image95=g,joint95=h,
                finding='positive' if min(g[0],h[0])>0 else ('negative' if max(g[1],h[1])<0 else 'uncertain'))
def summarize():
    record=read(Q/'recorded_during_run.json');checkfiles(record['files'])
    prov=read(Q/'provenance.json'); mask=read(Q/'masks.json')
    assert prov['manifest']==sha(P/'manifest.json') and prov['sha256']==M.HS==read(Q/'archive.json')['sha256']
    assert mask['source']==sha(Q/'provenance.json') and mask['rle_boxes']==sha(M.BOX) and mask['supplement']==sha(Q/'原掩膜复核.md')
    assert prov['development_overlap_bytes']==prov['development_overlap_gray']==0
    files=[Q/n for n in ['provenance.json','archive.json','recorded_during_run.json','补充诊断设计.md','原掩膜复核.md','masks.json']]
    files.extend([Path(__file__),Path(R.__file__),Path(M.__file__),M.BOX,R.CPP,ROOT/'scripts/metrics.py',ROOT/'scripts/steel_v3/severstal_source.py'])
    ix=boot();obs=[];diff=[];draw=hashlib.sha256(R.draws()).hexdigest()
    results={};smoke={};seen={};checks=[]
    for label in LABELS:
        series={};means={};delta={};truth=None
        for a in ARMS:
            yy=[];rows=[]
            for s in SEEDS:
                r,y,counts,pred,op,extra=check(a,s,label)
                files+=extra
                checks.append(r['max_check_error'])
                if truth is None:truth=counts
                np.testing.assert_array_equal(truth,counts)
                assert r['draws_sha']==draw
                if label=='mirror':
                    seen[a,s]=(pred,op)
                    if r['smoke']:
                        smoke[a]=r['smoke']
                        files.append(P/'predictions'/f"{a}_s{s}_smoke{r['smoke']['length']}.json.gz")
                else:
                    for item,old in zip((pred,op),seen[a,s],strict=True):np.testing.assert_array_equal(item,old)
                row=dict(total_pred=r['total_pred'])
                for k in KEYS:
                    for metric in ['ap','ap50','ap75','n']:row[k+'_'+metric]=r['points'][k][metric]
                for k in OP:row[k]=r['operating'][k]
                row['integer_membership_ap']=r['thin_by_rounded_pixels']['ap'] if label=='mirror' else row['slender_ap']
                rows.append(row);obs.append(dict(targets=label,method=NAME[a],seed=s,**row));yy.append(y)
            means[a]={k:float(np.mean([u[k] for u in rows])) for k in rows[0]}
            obs.append(dict(targets=label,method=NAME[a],seed='mean',**means[a]))
            series[a]=np.stack(yy)
        for a,b in PAIRS:
            pair=NAME[a]+'-'+NAME[b]
            delta[pair]={}
            for i,k in enumerate(KEYS):
                d=contrast(series[a][:,i],series[b][:,i],ix[a],ix[b]);delta[pair][k]=d
                d42,d43,d44=d['per_seed']
                diff.append(dict(targets=label,comparison=pair,metric=k,difference=d['difference'],
                    image_low=d['image95'][0],image_high=d['image95'][1],joint_low=d['joint95'][0],joint_high=d['joint95'][1],
                    d42=d42,d43=d43,d44=d44,finding=d['finding']))
        results[label]=dict(means=means,contrasts=delta)
    assert len(smoke)==2
    result=dict(tables=results,checks=dict(max_integration_error=max(checks),smoke=smoke,draw_hash=draw,
                   images=6666,predictions=9,replicates=N,seed_draws=20261226,image_draws=R.SEED),
          files={relative(p):sha(p) for p in set(files)})
    return result,obs,diff
def fmt(z):return f'{z:.4f}'
def signed(z):return f'{z:+.4f}'
def span(arr):return '['+', '.join(map(signed,arr))+']'
def markdown(result):
    title={'positive':'支持提高','negative':'支持降低','uncertain':'方向未定'}
    sm=result['checks']['smoke']
    s=['# Severstal 外部定位结果','',
       '冻结 GC10 权重，在 6,666 张带缺陷的外部图像上直接推理。R0 为原版，S 为未加 D3 的轻量学生，D3 为完整方法。每列为 42、43、44 三次均值，AP 和召回用百分数，差值用百分点。该任务忽略类别，分数不能与 NEU、GC10 的类别内 AP 横比。','',
       '[取样和时间线](核验口径.md) · [标注来源](provenance.json) · [原掩膜复核](原掩膜复核.md) · [逐次和均值](external_runs.csv) · [差值和逐种子结果](external_differences.csv) · [核验清单](summary.json)','']
    for key,label in LABELS.items():
        t=result['tables'][key];m=t['means'];d=t['contrasts']
        s+=['## '+('预设主表' if key=='mirror' else '补充复算')+' · '+label,'',
            f"全体 {m['r0']['all_n']:,.0f} 框，细长 {m['r0']['slender_n']:,.0f} 框。主读出保留外部程序的尾段插值。项目积分在实际最大召回处落零，细长组另忽略组外匹配。两套都用同一批预测。",'',
            '|方法|全体 AP50–95|细长 AP50–95|全体 AP50|细长 AP50|全体·项目|细长·项目|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for a in ARMS:
            s.append('|'+NAME[a]+'|'+'|'.join(fmt(m[a][k]) for k in ('all_ap','slender_ap','all_ap50','slender_ap50','all_project_ap','slender_project_ap'))+'|')
        s+=['','|差值|指标|均值差|图像 95%|图像与种子 95%|判断|','|---|---|---:|---:|---:|---|']
        for pair in ('D3-R0','D3-S','S-R0'):
            for k in KEYS:
                t=d[pair][k]
                s.append('|'+pair+'|'+TITLE[k]+'|'+signed(t['difference'])+'|'+span(t['image95'])+'|'+span(t['joint95'])+'|'+title[t['finding']]+'|')
        s+=['','### 置信度 0.25、IoU 0.50','',
            '|方法|全体精确率|全体召回|细长召回|先匹配全体后的细长召回|每张正图误报数|','|---|---:|---:|---:|---:|---:|']
        for a in ARMS:s.append('|'+NAME[a]+'|'+'|'.join(fmt(m[a][k]) for k in OP[-4:]+('fp_per_positive_image',))+'|')
        s+=['']
        if key=='mirror':
            s+=['原标注按浮点框判定 AR≥4。只将组别判断改为整数像素时共有 7,615 框，原 IoU 坐标不变，R0、S、D3 细长 AP 依次为 '+ '、'.join(fmt(m[a]['integer_membership_ap']) for a in ARMS)+'%。','']
    s+=['## 证据边界','',
        '- 每个种子分别全图排序评 AP，再平均。按原图同步重采 5,000 次，联合区间另将两边种子独立重采。两类区间下界都为正才标注支持提高，上界都为负才标注支持降低。辅助对比未经多重比较校正。缺乏卷材编号，图像间相关性可能使区间偏窄。',
        '- 外部公开标注未参与拟合。评估覆盖正图，缺少可核实的无缺陷对照。每正图误报不代表无缺陷图误报率。外部类别合并为一种，未验证跨域分类和生产部署。',
        '- 427 张镜像图的框相对于原始掩膜连通区域共少 1,463 个。原掩膜使用四类各自的 8 连通区域外接框，不能假设每个区域都对应一个独立物理缺陷。',
        '- 原图每次前向只覆盖宽度 512，4 窗合并不跨窗拼框。按掩膜框核算，至少 182 个细长框不可能由任一单窗达到 IoU 0.50。该限制对三种方法相同。',
        f"- 早期排错的 R0 42 和 S 42 与同一完整结果的前缀逐帧相同数为 {sm['r0']['identical']}/{sm['r0']['length']} 和 {sm['student']['identical']}/{sm['student']['length']}。执行中补录输入和程序摘要，未作事前时间戳盲测。没有重选模型或删除种子。",
        f"- 两版标注 × 九份预测的 AP 积分与抽样展开抽查最大绝对误差为 {result['checks']['max_integration_error']:.3g}（0–1 标度）。预设主表九份原始 AP50–95、AP50、AP75 复算均通过。",'']
    return '\n'.join(s)
if __name__=='__main__':
    if 'unit' in sys.argv:
        m1=check('r0',42,'mirror');m2=check('r0',42,'rle')
        for a,b in zip(m1[3:5],m2[3:5]):np.testing.assert_array_equal(a,b)
        w=boot()
        z=np.stack(3*[m1[1][0]])
        assert contrast(z,z,w['student'],w['r0'])['joint95']==[0.,0.]
        print('reader and bootstrap indexing verified, no outputs written')
    else:
        res,obs,delta=summarize()
        out=markdown(res)
        table(Q/'external_runs.csv',obs);table(Q/'external_differences.csv',delta)
        write(Q/'summary.json',res)
        emit(Q/'外部结果.md',out.encode())
        for label in LABELS:print(label,[round(res['tables'][label]['means'][a]['slender_ap'],5) for a in ARMS])

