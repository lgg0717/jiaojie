"""Post-hoc, same-checkpoint sensitivity for internal comparisons. Keep original intervals."""
from scripts.steel_v3.severstal_summary import ROOT,Q,read,write,sha,relative,table,emit
from pathlib import Path
import numpy as np
T={'student':'裸学生 S','direct':'直接边界回归','absolute':'绝对 IoU','blind':'去灰度','exchange':'交换采样轴',
   'position':'只调位置','score':'只调分数','clip':'只裁边','no_quality':'去质量','no_cost':'去形状代价',
   'no_guard':'去动作约束','additive':'只加分子','aspect':'解析长短比'}
MET=('slender','all','slender_without_dominant','all_without_dominant','other')
PRO=Q/'同编号读出敏感性约定.md'
def main():
    rng=np.random.default_rng(20261228)
    pick=rng.integers(0,3,(5000,3))
    cols=np.arange(1,5001)[:,None]
    rows=[];paths=[PRO,Path(__file__)]
    for ds in ('neu','gc10'):
        for role in ('best','last'):
            p=Q.parent/'gain'/ds/(role+'.json')
            report=read(p);f=ROOT/f'runs/steel_v3/gain/{ds}/{role}/curves.npz'
            assert report['files'][relative(f)]==sha(f)
            assert set(report['comparisons'])==set(T)|{'unified','r0'}
            paths.extend([f,p])
            with np.load(f,allow_pickle=False) as z:
                for met in MET:
                    base=z['full_'+met]
                    assert base.shape[0]==3
                    draw=[];means=[]
                    for key in T:
                        record=report['comparisons'][key][met]
                        other=z[key+'_'+met]
                        assert base.shape==other.shape
                        diff=base-other
                        np.testing.assert_allclose(base[:,0],record['scores'],rtol=0,atol=1.e-10)
                        np.testing.assert_allclose(other[:,0],record['reference_scores'],rtol=0,atol=1.e-10)
                        assert np.isfinite(diff[:,:5001]).all()
                        v=diff[:,0]
                        obs=v.mean()
                        assert abs(obs-record['value'])<1.e-10
                        means.append(obs)
                        x=diff[pick,cols].mean(1);draw.append(x)
                        np.testing.assert_allclose(x[:10],[diff[r,j].mean() for j,r in enumerate(pick[:10],1)],rtol=0,atol=1.e-12)
                        low,high=np.percentile(x,[2.5,97.5])
                        rows.append(dict(dataset=ds,role=role,metric=met,control=key,s42=v[0],s43=v[1],s44=v[2],difference=obs,
                              formal_lo=record['joint95'][0],formal_hi=record['joint95'][1],paired_lo=low,paired_hi=high))
                    dev=np.max(np.abs(np.stack(draw)-np.array(means)[:,None]),axis=0)
                    w=np.percentile(dev,95)
                    for d in rows[-len(T):]:
                        d.update(common_width=w,band_lo=d['difference']-w,band_hi=d['difference']+w)
    table(Q/'development_coupled.csv',rows)
    write(Q/'development_coupled.json',dict(files={relative(f):sha(f) for f in [*paths,Q/'development_coupled.csv']},
         controls=list(T),n=len(rows),metrics=list(MET),rng=20261228,reps=5000))
    md=['# 同一学生权重下，消融差异能否稳定复现','',
        '[补充口径](同编号读出敏感性约定.md) · [全部指标、逐编号及末轮](development_coupled.csv) · [原始独立编号读出](dev_intervals.csv)','',
        '正式联合区间让两边各自抽取训练编号。补充配对区间按选择好的同一检测器编号比较，并同步重采来源。共享训练轨迹时，两种区间的宽度可能不同。最右列以本库、本轮次、本指标全部内部对照中绝对偏差的最大值构造共同半宽。每库仅三个编号，这一列用于显示多重对照的敏感性。','',
        '下表为全类最佳检查点的细长 AP50–95 差值，均以完整 D3 减去对照，单位为百分点。','']
    def point(v):return f'{v:+.3f}'
    def ci(a,b):return f'[{point(a)}, {point(b)}]'
    for ds in ['neu','gc10']:
        md+=['## '+ds.upper(),'','|对照|均值差|原联合 95%|同编号配对 95%|共同半宽范围|','|---|---:|---:|---:|---:|']
        for r in rows:
            if (r['dataset'],r['role'],r['metric'])!=(ds,'best','slender'):continue
            md.append('|'+ '|'.join([T[r['control']],point(r['difference']),ci(r['formal_lo'],r['formal_hi']),
                        ci(r['paired_lo'],r['paired_hi']),ci(r['band_lo'],r['band_hi'])])+'|')
        md+=['']
    md+=['## 解释边界','',
        '调分、位移和裁边的贡献不能把多个相对差值直接相加。直接回归、绝对质量、去灰度与换轴是独立重拟合的局部头。其余控制属于共享主头或共享学生的不同读出。即使同编号重采给出较窄的区间，仍只说明既有学生权重上的条件表现。所有判断以原始预设为准。','']
    emit(Q/'同编号读出敏感性.md','\n'.join(md).encode())
    print('verified',len(rows),'paired and formal contrasts')
if __name__=='__main__':main()

