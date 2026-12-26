"""Self-contained visual evidence with separate axes for distinct tasks."""
from scripts.steel_v3.paper_evidence import *
from scripts.steel_v3.severstal_summary import span,fmt,signed
from html import escape
from math import ceil,floor
def fmt3(x):return f'{x:.3f}'
def rows(name):
    with (Q/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def grid(h,seq):
    def cells(t,items):return '<tr>'+''.join('<'+t+'>'+escape(str(x))+'</'+t+'>' for x in items)+'</tr>'
    return '<div class="scroll"><table><thead>'+cells('th',h)+'</thead><tbody>'+''.join(cells('td',r) for r in seq)+'</tbody></table></div>'
def forest(title,items,unit,precision=3):
    assert items
    low=floor(min(0,min(z[2] for z in items))/unit)*unit
    high=ceil(max(unit,max(z[3] for z in items))/unit)*unit
    if low==0:low=-unit
    num=round((high-low)/unit)
    assert num<=15
    coord=lambda x:268+413*(x-low)/(high-low)
    w,h=1060,97+42*len(items)
    ff=lambda x:format(x,'+.'+str(precision)+'f')
    ov=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(title)}" viewBox="0 0 {w} {h}" style="font-family:Microsoft YaHei,Arial,sans-serif;background:white"><rect width="{w}" height="{h}" fill="#fff"/>']
    def label(x,y,t,size=16,co='#213a4b',anchor='start',weight='400'):
        ov.append(f'<text x="{x:.2f}" y="{y}" fill="{co}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(t)}</text>')
    label(14,27,title,19,weight='700');label(1036,26,'差值与联合 95% 区间 / 百分点',15,'#446175','end')
    for i in range(num+1):
        value=low+unit*i;x=coord(value);zero=abs(value)<1e-9
        col='#637e91' if zero else '#e2e9ed'
        ov.append(f'<path d="M{x:.2f} 46 V{h-39}" stroke="{col}" stroke-width="{2 if zero else 1}"/>')
        label(x,h-13,'0' if zero else f'{value:g}',13,'#446175','middle')
    for i,(name,mid,lo,hi) in enumerate(items):
        y=66+42*i;x=coord(mid);l=coord(lo);r=coord(hi)
        co='#087a72' if lo>0 else '#b14b26' if hi<0 else '#475d74'
        label(14,y+6,name)
        ov.append(f'<path d="M{l:.2f} {y} H{r:.2f} M{l:.2f} {y-7}v14 M{r:.2f} {y-7}v14" fill="none" stroke="{co}" stroke-width="2.7"/>')
        ov.append(f'<circle cx="{x:.2f}" cy="{y}" r="6.5" fill="{co}" stroke="white" stroke-width="1.2"/>')
        label(1036,y+5,ff(mid)+'   ['+ff(lo)+', '+ff(hi)+']',17,co,'end','600')
    return ''.join(ov)+'</svg>'
CSS="""*{box-sizing:border-box}body{max-width:1190px;margin:0 auto;padding:28px 4%;font:16px/1.72 "Microsoft YaHei",Arial,sans-serif;color:#152e40;background:#f2f5f5}header,section{padding:24px 30px;background:white;border:1px solid #d4dfe2;border-radius:12px;margin:16px 0}header{background:#0f3046;color:white;border:none}header p{color:#dcf1f2}h1{font-size:clamp(24px,3.1vw,37px);line-height:1.32;margin:12px 0}h2{font-size:22px;line-height:1.35;margin:0 0 15px}h3{font-size:17px}p{margin:9px 0}a{color:#006b70;text-decoration:underline;text-underline-offset:3px}small{color:#4d6978}header small{color:#95dad0;letter-spacing:.12em}.scroll{overflow-x:auto}table{border-collapse:collapse;margin:12px 0;width:100%;font-size:15px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:7px 11px;border-bottom:1px solid #dfe6e9}td:first-child,th:first-child{text-align:left}th{background:#ebf1f3}tr:hover{background:#e1f4f1}svg{display:block;width:100%;min-width:755px;margin:10px auto}.callout{border-left:4px solid #b65833;padding:9px 15px;background:#fff4ec}.band{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}.band div{padding:12px 16px;background:#eff6f5;border-radius:8px}.band b{display:block;color:#0a6664;font-size:24px}.note{font-size:14px;color:#476473}nav{display:flex;flex-wrap:wrap;gap:5px 22px}details{margin:14px 0}summary{cursor:pointer;color:#075d64;font-weight:700}
@media(max-width:730px){section,header{padding:15px}.band{grid-template-columns:1fr}body{padding:10px}table{font-size:14px}}
@media print{@page{size:A4;margin:12mm}body{padding:0;font:10pt/1.5 "Microsoft YaHei",sans-serif;background:white}h1{font-size:21pt}header,section{break-inside:avoid;margin:0 0 14px;padding:12px;border:none}header,header small,header p{background:white;color:#132d40}svg{min-width:0}td,th{padding:4px;font-size:9pt}nav,details{display:none}}"""
def main():
    audit=read(Q/'dev_audit.json')['data'];external=read(Q/'summary.json')['tables']
    limits=read(Q/'limits_summary.json');dscores={ds:read(G/ds/'best.json')['comparisons'] for ds in DATA}
    pairs={ds:read(Q/f'paired_{ds}.json') for ds in DATA}
    dnames={'positive':'两类区间均支持提高','negative':'两类区间均支持降低','uncertain':'两类区间未同时支持同一方向'}
    chart1=[];chart2=[]
    for ds in DATA:
        for base,k,l in [('r0','slender','细长 · D3 − R0'),('student','slender','细长 · D3 − S'),('r0',MET[2],'去主导类 · D3 − R0'),('r0','all','全类 · D3 − R0')]:
            d=dscores[ds][base][k];chart1.append((ds.upper()+'　'+l,d['value'],*d['joint95']))
    for t,name in [('mirror','镜像'),('rle','掩膜')]:
        for k,n in [('slender','细长'),('all','全体')]:
            for a in ['D3-R0','D3-S']:
                d=external[t]['contrasts'][a][k];chart2.append((name+' · '+n+'　'+a,d['difference'],*d['joint95']))
    c1=forest('开发验证  /  类别内 AP50–95',chart1,2)
    c2=forest('外部评估  /  忽略类别的 AP50–95',chart2,next(x for x in (.02,.05,.1,.2,.5,1,2) if max(a[3] for a in chart2)-min(a[2] for a in chart2)<10*x),4)
    main=external['mirror']['means'];alt=external['rle']['means']
    h=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>细长钢材缺陷检测 · 论文证据</title><style>'+CSS+'</style><body>',
       '<header><small>钢材表面检测　/　轻量模型　/　研究证据</small><h1>开发验证提高，跨数据源定位仍然困难</h1>',
       '<p>原版 YOLO11n 记作 R0，压缩恢复后的学生记作 S，增加短轴窄条解码与排序的完整方法记作 D3。U1 是较早的剖面与树模型对照。</p></header>',
       '<nav><a href="#outer">外部评估</a><a href="#dev">开发验证</a><a href="#mech">消融与定位</a><a href="#budget">资源与速度</a><a href="细长逐框.html">查看 130 个细长标注</a></nav>',
       '<section id="outer"><h2>01　外部数据能支持什么</h2><div class="band"><div>外部正样本<b>6,666 张</b>固定四窗 · 三方法 × 三编号</div>',
       f"<div>D3 细长 AP · 预设<b>{fmt(main['gain']['slender_ap'])}%</b>镜像 7,611 个细长框</div><div>D3 细长 AP · 补充<b>{fmt(alt['gain']['slender_ap'])}%</b>掩膜 8,141 个细长框</div></div>",
       '<p>Severstal 公开带标注图像未用于模型训练或适配。外部类别统一合并为缺陷，用冻结的 GC10 权重定位。指标按每幅原图计数，9 份预测共同覆盖相同图像。</p>']
    e=[]
    for name,v in [('镜像 · 预设',main),('CSV 掩膜框',alt)]:
        for a,model in [('r0','R0'),('student','S'),('gain','D3')]:
            e.append([name,model]+[fmt(v[a][k]) for k in ['all_ap','slender_ap','slender_project_ap','slender_recall','fp_per_positive_image']])
    h+=[grid(['标注','方法','全体 AP','细长 AP','细长·项目积分','细长召回 %','每正图误报'],e),
        '<p class="note">AP50–95 单位为 %，召回与误报固定为置信度 0.25、IoU 0.50。项目积分不外推未召回的尾部，细长组还忽略组外真匹配。无可靠负样本，不能推断背景误报率。</p>',
        '<p class="callout">镜像相对四类原掩膜的 8 连通域框少了 1,463 个框，涉及 427 张图。两套标注都报告。D3 在外部的绝对定位精度低，缺少跨域可用的证据。</p></section>',
        '<section><h2>02　与原版和学生分别比较</h2><div class="scroll">'+c2+'</div>']
    for key,name in [('D3-R0','原版'),('D3-S','轻量学生')]:
        d=external['mirror']['contrasts'][key]['slender']
        h.append(f"<p>D3 相对{name}的预设细长差值为 {signed(d['difference'])} 点，图像区间 {span(d['image95'])}，联合区间 {span(d['joint95'])}。{dnames[d['finding']]}。</p>")
    h+=['<p class="note">5,000 次图像配对重采样。联合区间还独立重采两边的训练编号。图像来源卷材未知。外部不是竞赛隐藏测试集，没有测试外部类别识别能力。</p>',
        '<details><summary>切窗能解释多少漏检</summary><p>单窗无法达到 IoU 0.50 的细长区域有 182 / 8,141。按任意一条已有输出可覆盖任意多个真值的宽松口径，D3 在全部细长区域上的覆盖率为 '+fmt(limits['gain']['rates']['slender']['coverage50'])+'%。在能完整装进一个窗的细长框上，覆盖率为 '+fmt(limits['gain']['rates']['entire']['coverage50'])+'%。</p></details></section>',
        '<section id="dev"><h2>03　两库开发验证</h2><div class="scroll">'+c1+'</div><p>两库都使用同一公式并分别拟合权重。主指标在原图长短比至少为 4 的真值上按类别框数加权，全类 mAP 按类别等权。开发集反复用于方法开发。</p>']
    data=[]
    for ds in DATA:
        for a,n in LABEL.items():
            m=audit[ds]['matrix']['best'][a]
            data.append([ds.upper(),n]+[fmt3(m[k]) for k in ['slender','all',MET[2],'other']])
    h+=[grid(['数据集','模型','细长 AP','全类 mAP','去主导类细长 AP','非细长 AP'],data),'<p class="note">NEU 原版为五次，其他为三次。区间同步重采图像来源或卷材，并独立重采两边的训练编号。绿色为下界大于零，横轴单位为百分点。两张图的刻度不同。</p></section>',
        '<section><h2>04　去掉焊缝线后还有多少证据</h2>',
        '<p>GC10 的 66 个细长框中，43 个属于焊缝线。按类别框数分解，14.000 点增量中焊缝线贡献 12.658 点。去焊缝线后剩余 23 个框，来自 22 张图及 18 个卷材。</p>',
        '<p class="callout">去焊缝后，3.850 点均值增量几乎都来自油斑和水斑。这两类共 8 个框，贡献 3.872 点。将其余 15 个框所属的类别重新加权，差值为 −0.034 点。这是事后分解，未改变原判。<a href="residual_classes.csv">逐类核对</a></p>',
        grid(['方法','42 命中','43 命中','44 命中','三次全漏','三次全中'],[[r[k] for k in ('arm','hit42','hit43','hit44','never','always')] for r in rows('dev_object_counts') if r['dataset']=='gc10' and r['group']=='residual' and r['iou']=='50']),
        '<p>置信度 0.25、IoU 0.50 下，D3 与 S 的总命中数相同。相对 S，一个目标命中次数增加，一个减少。来自未见卷材的两个非焊缝细长框均未检出。<a href="细长逐框.html">按原图核查</a></p></section>',
        '<section id="mech"><h2>05　机制归因</h2>']
    vals=[]
    for ds in DATA:
        for a,n in [('direct','直接边界回归'),('score','仅调分'),('position','仅改位置'),('unified','U1')]:
            x=dscores[ds][a]['slender'];vals.append([ds.upper(),n,fmt3(x['reference']),signed(x['value']),span(x['joint95'])])
    h+=[grid(['数据集','对照','对照细长 AP','D3 减对照','联合 95%'],vals),
        '<p>完整方法提高了相对 S 的细长 AP，但与直接回归、仅改分数的差异区间均跨零。下表把 S 原本匹配的候选固定，仅比较位置，单位为 IoU，未乘 100。</p>']
    vals=[]
    for ds in DATA:
        x=pairs[ds]['fixed']['slender']
        for a,n in [('clip','仅裁边'),('direct','直接回归')]:
            f=x['comparisons'][a];vals.append([ds.upper(),n,fmt(x['means'][a]['iou']),fmt(x['means']['full']['iou']),
                signed(f['full_minus_control']['iou']),span(f['interval']['iou'])])
    h+=[grid(['数据集','对照','对照 IoU','D3 IoU','差值','配对 95%'],vals),
        '<p class="note">同次前向诊断限定为 S 已在置信度 0.25、IoU 0.30 下能匹配的目标。历史原始检测存档的逐值重放情况详见定位与重放表。</p></section>',
        '<section id="budget"><h2>06　轻量化与实测耗时</h2><p>相对 R0，参数等价量约降 26%，估算操作量约降 26%。在本机的同级混合精度实现中，D3 用时低于 U1，高于 R0。</p>']
    vals=sorted((r for r in rows('dev_speed') if r['input']=='square' and r['precision']=='fp16'),key=lambda r:(r['dataset'],['R0','S','D3','U1'].index(r['arm'])))
    h+=[grid(['数据集','模型','中位 ms','P95 ms','同配置细长 AP','同配置全类 mAP'],[[r['dataset'].upper(),r['arm']]+[fmt3(float(r[k])) for k in ['p50_ms','p95_ms','slender_AP','all_AP']] for r in vals]),
        '<p class="note">RTX 5060 Laptop，640 方图，批 1，CUDA 图，24 次预热，144 次测量，三组统计量取中位数。此处精度同为方图、批 1 实测。不能将单图耗时套用到外部四窗任务。</p></section>',
        '<nav><a href="external_runs.csv">外部逐次结果</a><a href="external_differences.csv">外部区间</a><a href="dev_intervals.csv">开发区间</a><a href="dev_operating.csv">开发工作点</a><a href="dev_speed.csv">精度与时间</a><a href="paired_effects.csv">固定位置效果</a></nav></body></html>']
    emit(Q/'开发差值.svg',c1.encode());emit(Q/'外部差值.svg',c2.encode());emit(Q/'论文证据.html','\n'.join(h).encode())
if __name__=='__main__':main()

