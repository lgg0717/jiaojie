"""Tables for the paired controls. Distinguish conditional geometry and global AP."""
from scripts.steel_v3.paper_evidence import *
from scripts.steel_v3.severstal_summary import span,signed,fmt
def textrow(seq):return '|'+'|'.join(map(str,seq))+'|'
def report():
    out=[];deltas=[];compare=[]
    md=['# 同一前向输出的核验','','[核验设计](同次前向核验.md) · [全部固定位置比较](paired_effects.csv) · [开发结果与本次重放](paired_ap.csv) · [逐值核对](paired_rows.csv)','',
        '本项在开发主表形成后进行。对冻结学生在同一次前向的原始输出及 D3 输出分别做 NMS 和指标计算。随后固定原始 S 的候选与匹配，只比较位置。所有 AP 差值为百分点，IoU 结果为 0–1 原值。','']
    for ds in DATA:
        x=doc(Q/f'paired_{ds}.json');yes=x['exact_replay']
        md+=['## '+ds.upper(),'','与两路历史存档逐值一致。' if yes else '至少一路的当前输出与历史存档不完全一致。本节是同次前向敏感性检查。正式表格保持原值。','',
            '|编号|方法|逐值相同图数 / 总数|框数不同的图数|框数相同图中同序坐标最大差|','|---|---|---:|---:|---:|']
        for row in x['archive_checks']:
            for a in ('student','full'):
                b=row[a];m=max(b['max_difference_at_equal_index'][:4])
                compare.append(dict(dataset=ds,seed=row['seed'],method=LABEL[a],frames=b['frames'],exact=b['same'],
                   unequal_counts=b['different_row_counts'],previous=b['old_total'],now=b['current_total'],max_xyxy_index=m,
                   max_score_index=b['max_difference_at_equal_index'][4],max_class_index=b['max_difference_at_equal_index'][5]))
                md.append(textrow([row['seed'],LABEL[a],f"{b['same']} / {b['frames']}",b['different_row_counts'],f'{m:.6f}']))
        md+=['','同序差会包含重排，不能直接解释为同一目标移动的像素数。','',
             '|指标|本次 S|本次 D3|差值|联合 95%|较正式差值变化|','|---|---:|---:|---:|---:|---:|']
        for key,n in zip(MET,('全类','细长','去主导细长','非细长','去主导全类')):
            t=x['ap_difference'][key]
            diff=x['delta_from_archive'][key]
            deltas.append(dict(dataset=ds,metric=key,student=t['reference'],full=t['candidate'],diff=t['value'],
                      lower=t['joint95'][0],upper=t['joint95'][1],student_change=diff['reference'],
                      full_change=diff['candidate'],contrast_change=diff['value']))
            md.append(textrow([n,fmt(t['reference']),fmt(t['candidate']),signed(t['value']),span(t['joint95']),f"{diff['value']:+.6f}"]))
        md+=['','### 冻结匹配后的条件定位','','S 在置信度 0.25、IoU 0.30 下先作同类一对一匹配。对已匹配位置比较两组坐标，不再排序或重新 NMS。分母用三个编号各自的匹配数。','',
             '|组别|每次真值数|匹配数 42 / 43 / 44|位于前 64 个位置|','|---|---:|---:|---:|']
        for part,n in zip(('slender','residual','dominant','other'),('细长','去主导细长','仅主导细长','非细长')):
            r=x['fixed'][part]['per_run'];assert len(set(r['labels']))==1
            md.append(textrow([n,r['labels'][0],' / '.join(map(str,r['matched'])),' / '.join(map(str,r['peak64']))]))
        md+=['','|组别|D3 减对照|D3 平均 IoU|对照平均 IoU|差值|配对 95%|','|---|---|---:|---:|---:|---:|']
        for k,title in zip(('slender','residual','dominant','other'),('细长','去主导细长','仅主导细长','非细长')):
            group=x['fixed'][k]
            for a,stats in group['comparisons'].items():
                for metric,y in stats['full_minus_control'].items():
                    h=stats['interval'][metric]
                    left=group['means']['full'][metric];right=group['means'][a][metric]
                    close(left-right,y)
                    out.append(dict(dataset=ds,group=k,control=a,metric=metric,full=left,reference=right,
                         difference=y,lo=h[0],hi=h[1],valid=stats['valid'],higher_iou=stats['gain'],lower_iou=stats['damage'],
                         unchanged_iou=stats['unchanged']))
            for a,n in [('clip','仅裁边'),('direct','直接边界回归')]:
                if not group['comparisons']:continue
                t=group['comparisons'][a]
                md.append(textrow([title,n,fmt(group['means']['full']['iou']),fmt(group['means'][a]['iou']),
                          signed(t['full_minus_control']['iou']),span(t['interval']['iou'])]))
        md+=['']
    md+=['## 解释','','固定位置用相同编号配对重采，AP 仍按正式协议两侧分别独立重采。配对 IoU 只描述学生原先能定位到的候选。IoU 为正增量与总体 AP 有正增量是不同命题，漏检、重复框与排序均会影响 AP。高低计数为标注和编号的观测组合，不能当作互相独立的样本。多重控制不作确证性推断。','']
    table(Q/'paired_effects.csv',out);table(Q/'paired_ap.csv',deltas);table(Q/'paired_rows.csv',compare)
    emit(Q/'定位与重放.md','\n'.join(md).encode())
if __name__=='__main__':report()

