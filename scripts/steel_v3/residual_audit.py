"""Retrospective decomposition of non-dominant slender AP by class and by source."""
from scripts.steel_v3.paper_evidence import *
from scripts.steel_v3.severstal_summary import span
import itertools
def run():
    contrib=[];leave=[];desc={};src=[]
    for ds in DATA:
        for role in ('best','last'):
            docu=doc(G/ds/f'{role}.json')
            v={k:docu['reads'][k]['mean']['groups']['slender']['classes'] for k in LABEL}
            present=sorted(k for k,u in v['full'].items() if k!=MAJOR[ds] and u['n'])
            n=sum(v['full'][k]['n'] for k in present)
            assert n=={'neu':30,'gc10':23}[ds]
            for a in LABEL:
                assert all(v[a][k]['n']==v['full'][k]['n'] for k in present)
            for a in ['r0','student']:
                d=docu['comparisons'][a][MET[2]]
                by={k:v['full'][k]['n']*(v['full'][k]['ap']-v[a][k]['ap']) for k in present}
                close(sum(by.values())/n,d['value'])
                desc[ds,role,a]=dict(d=d,per_class=by,n=n,v=v)
                for k in present:
                    diff=v['full'][k]['ap']-v[a][k]['ap']
                    contrib.append(dict(dataset=ds,role=role,vs=LABEL[a],category=k,n=v[a][k]['n'],residual_n=n,
                          reference=v[a][k]['ap'],d3=v['full'][k]['ap'],diff=diff,contribution=by[k]/n))
                for k in (1,2):
                    for removed in itertools.combinations(present,k):
                        keep=[t for t in present if t not in removed]
                        size=sum(v[a][t]['n'] for t in keep)
                        delta=sum(by[t] for t in keep)/size
                        leave.append(dict(dataset=ds,role=role,vs=LABEL[a],removed_count=k,removed='+'.join(removed),
                                          remaining_objects=size,remaining_difference=delta))
                src.append(dict(dataset=ds,role=role,vs=LABEL[a],residual_n=n,delta=d['value'],
                        drop_source_min=d['drop_source_range'][0],drop_source_max=d['drop_source_range'][1],
                        drop_seed_min=min(d['drop_seed']+d['drop_reference_seed']),
                        drop_seed_max=max(d['drop_seed']+d['drop_reference_seed']),
                        source_low=d['source95'][0],source_high=d['source95'][1],seed_low=d['seed95'][0],seed_high=d['seed95'][1],
                        joint_low=d['joint95'][0],joint_high=d['joint95'][1]))
    lines=['# 去主导类后的细长 AP 由哪些类别贡献','','[全部贡献](residual_classes.csv) · [逐项移除敏感性](residual_removals.csv) · [来源和种子诊断](residual_stability.csv)','',
           '开发主表读出后做的事后解释。分母为去掉主导类后剩余的细长框，NEU 为 30，GC10 为 23。下表取全类最佳轮。类别贡献等于该类细长 AP 差值乘以该类框数占比，单位为百分点。各类按原规定独立计算 AP。这里的重加权只回答指标由哪些类构成，不改变训练、候选或正式结论。','']
    for ds in ('gc10','neu'):
        lines+=['## '+ds.upper(),'','|类别|框数|R0|S|D3|对 R0 贡献|对 S 贡献|','|---|---:|---:|---:|---:|---:|---:|']
        a=desc[ds,'best','r0'];v=a['v'];n=a['n']
        for k in a['per_class']:
            lines.append(f"|{k}|{v['r0'][k]['n']}|"+'|'.join(f"{v[z][k]['ap']:.3f}" for z in ['r0','student','full'])+'|'+
                         '|'.join(f"{desc[ds,'best',z]['per_class'][k]/n:+.3f}" for z in ['r0','student'])+'|')
        lines.append('|合计|'+str(n)+'|'+ '|'.join(f"{sum(v[z][k]['n']*v[z][k]['ap'] for k in a['per_class'])/n:.3f}" for z in ['r0','student','full'])+'|'+
                  '|'.join(f"{desc[ds,'best',z]['d']['value']:+.3f}" for z in ['r0','student'])+'|')
        lines+=['']
        if ds=='gc10':
            lines+=['### 油斑和水斑的影响','']
            for arm in ('r0','student'):
                t=desc[ds,'best',arm]
                two=sum(t['per_class'][k] for k in ['oil_spot','water_spot'])/n
                remainder=(t['d']['value']-two)*n/15
                lines.append(f"相对 {LABEL[arm]}，油斑与水斑共 8 个框贡献 {two:+.3f} 点。若只对其余 15 个非焊缝细长框所在的类别重新加权，D3 与 {LABEL[arm]} 的差值为 {remainder:+.3f} 点。")
            lines+=['','这两个类别来自读完主表后的分解。不能将排除它们后的分数作为替代主指标。AR≥4 衡量标注矩形的长短比，长条形斑点也会入组，不等于裂纹或划痕的物理形态。保留全部单类和两类移除组合供核对。','']
        for arm in ('r0','student'):
            d=desc[ds,'best',arm]['d']
            lines+=[f"D3 对 {LABEL[arm]} 的差值为 {d['value']:+.3f} 点，删一个来源的差值范围为 {span(d['drop_source_range'])}。仅重采训练编号时为 {span(d['seed95'])}，仅重采来源时为 {span(d['source95'])}，联合 95% 区间为 {span(d['joint95'])}。"]
        lines+=['']
        for subset in (1,2):
            rows=[r for r in leave if r['dataset']==ds and r['role']=='best' and r['vs']=='R0' and r['removed_count']==subset]
            minimum=min(rows,key=lambda r:r['remaining_difference']);maximum=max(rows,key=lambda r:r['remaining_difference'])
            lines.append(f"额外去掉任意 {subset} 个有标注的类别，共 {len(rows)} 种组合。对 R0 的差值范围为 [{minimum['remaining_difference']:+.3f}, {maximum['remaining_difference']:+.3f}]，最小值对应 {minimum['removed']}。")
        lines+=['']
    lines+=['删除一个来源或类别的敏感性范围不具有置信区间的含义。单个未见卷材样本很少，无法证明独立来源的有效性。删除诊断未用于挑选模型。','']
    table(Q/'residual_classes.csv',contrib);table(Q/'residual_removals.csv',leave);table(Q/'residual_stability.csv',src)
    emit(Q/'去主导类贡献.md','\n'.join(lines).encode())
    print([l for l in lines if '油斑与' in l])
if __name__=='__main__':run()

