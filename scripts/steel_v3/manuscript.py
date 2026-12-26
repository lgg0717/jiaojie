"""Build the Chinese methods/results draft from the audited tables in this project."""
from pathlib import Path
import csv,os,json,sys,io,zipfile,hashlib
from lxml import etree
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as ALIGN
from docx.enum.table import WD_TABLE_ALIGNMENT as TA, WD_CELL_VERTICAL_ALIGNMENT as VA
from docx.shared import Pt, Inches,RGBColor
from docx.oxml import OxmlElement as el
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE as ST
from docx.enum.table import WD_ROW_HEIGHT_RULE as RH
from docx.enum.section import WD_ORIENT
ROOT=Path(__file__).resolve().parents[2]
Q=ROOT/'reports/steel_v3/independent'
G=Q.parent/'gain'
DRAFT=ROOT/'runs/steel_v3/doc_review'
SKILL=Path(os.environ['DOCSKILL'])
sys.path.insert(0,str(SKILL/'scripts'))
from insert_note import insert_note
SOURCES={
 'sab':('Jiaqi Wang et al., “Side-Aware Boundary Localization for More Precise Object Detection,” arXiv:1912.04260, rev. 2020, sec. 3.','Side-Aware Boundary Localization for More Precise Object Detection','https://arxiv.org/abs/1912.04260'),
 'iou':('Borui Jiang et al., “Acquisition of Localization Confidence for Accurate Object Detection,” arXiv:1807.11590, 2018, sec. 3.','Acquisition of Localization Confidence for Accurate Object Detection','https://arxiv.org/abs/1807.11590'),
 'tad':('Huajun Dong et al., “TAD-YOLO11n: A Lightweight Network with Multiscale Feature Enhancement for Steel Surface Defect Inspection,” Machines 14, no. 8 (2026), 845, abstract.','TAD-YOLO11n: A Lightweight Network with Multiscale Feature Enhancement for Steel Surface Defect Inspection','https://www.mdpi.com/2075-1702/14/8/845'),
 'neu':('Kechen Song, “NEU Surface Defect Database,” Northeastern University, NEU-DET annotations.','NEU Surface Defect Database','https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm'),
 'gc':('Xiaoming Lv et al., “Deep Metallic Surface Defect Detection: The New Benchmark and Detection Network,” Sensors 20, no. 6 (2020), 1562, GC10-DET dataset, “Welding line.”','Deep Metallic Surface Defect Detection: The New Benchmark and Detection Network','https://www.mdpi.com/1424-8220/20/6/1562'),
 'sev':('Severstal, “Severstal: Steel Defect Detection,” Kaggle, 2019, data description.','Severstal: Steel Defect Detection','https://www.kaggle.com/competitions/severstal-steel-defect-detection/data'),
 'mirror':('rohanath, “Severstal Steel Detection,” Hugging Face Datasets, snapshot 65ba215, train.csv and train/images.','Severstal Steel Detection','https://huggingface.co/datasets/rohanath/severstal-steel-detection/tree/main')
}
def read(p):return json.loads(p.read_text('utf8'))
def rows(stem):
    with (Q/(stem+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def plus(z,d=3):
    return f'{float(z):+.{d}f}'.replace('-','−')
def num(z,d=3):return f'{float(z):.{d}f}'.replace('-','−')
def inter(span,d=3):return '['+', '.join(num(z,d) for z in span)+']'
def contrast(x,k='value',d=3):return plus(x[k],d)+' '+inter(x['joint95'],d)
def font(style,pt,bold=False,east='宋体'):
    style.font.name='Times New Roman';style.font.size=Pt(pt)
    style.font.bold=bold;style.font.color.rgb=RGBColor.from_string('12181D')
    f=style.element.get_or_add_rPr().rFonts
    for prop in list(f.attrib):
        if prop.lower().endswith('theme'):del f.attrib[prop]
    for k,v in dict(ascii='Times New Roman',hAnsi='Times New Roman',cs='Times New Roman',eastAsia=east).items():f.set(qn('w:'+k),v)
def configure():
    global doc,notes
    doc=Document();notes=[]
    section=doc.sections[0];section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.left_margin=section.right_margin=section.top_margin=section.bottom_margin=Inches(1)
    section.footer_distance=Inches(.48)
    doc.core_properties.author='';doc.core_properties.last_modified_by=''
    doc.core_properties.title='面向细长缺陷的钢材表面缺陷轻量化检测方法研究'
    doc.core_properties.subject='方法、开发验证与外部评估'
    for k,size,bold,ea in [('Normal',12,False,'宋体'),('Title',17,True,'黑体'),('Heading 1',15,True,'黑体'),('Heading 2',13,True,'黑体'),('Footer',10,False,'宋体'),('Footnote Text',9.5,False,'宋体'),('Data',10.5,False,'宋体'),('Legend',10.5,True,'黑体'),('Tablenote',10.5,False,'宋体')]:
        st=doc.styles[k] if k in doc.styles else doc.styles.add_style(k,ST.PARAGRAPH)
        if k!='Normal':st.base_style=doc.styles['Normal']
        font(st,size,bold,ea)
        pf=st.paragraph_format;pf.line_spacing=1.1
        pf.space_before=Pt(0);pf.space_after=Pt(6);pf.widow_control=True
        if k in ('Heading 1','Heading 2','Legend','Title'):
            pf.keep_with_next=True;pf.keep_together=True
            pf.space_before=Pt(11 if k=='Heading 1' else 7 if k!='Title' else 0)
            pf.space_after=Pt(6 if k!='Legend' else 4)
        if k in ('Footer','Footnote Text','Data'):
            pf.line_spacing=1.0;pf.space_after=Pt(0)
        if k=='Tablenote':pf.space_before=Pt(4);pf.line_spacing=1.05
        for border in st.element.xpath('./w:pPr/w:pBdr'):border.getparent().remove(border)
    foot=section.footer.paragraphs[0];foot.style='Footer';foot.alignment=ALIGN.CENTER
    f=el('w:fldSimple');f.set(qn('w:instr'),'PAGE');foot._p.append(f)
def p(s,style='Normal',center=False):
    para=doc.add_paragraph(style=style)
    if center:para.alignment=ALIGN.CENTER
    elif style=='Normal':para.alignment=ALIGN.JUSTIFY
    import re
    for chunk in re.split(r'(\[\[[a-z]+\]\])',s):
        if chunk.startswith('[['):
            ref=chunk[2:-2];notes.append(ref);para.add_run(chunk)
        elif chunk:para.add_run(chunk)
    return para
def hd(s):return p(s,'Heading 1')
def sub(s):return p(s,'Heading 2')
def small(s):return p(s,'Tablenote')
def mtext(s):
    run=el('m:r');t=el('m:t');t.set(qn('xml:space'),'preserve');t.text=s;run.append(t);return run
def items(dst,bits):
    for part in bits:
        if isinstance(part,str):dst.append(mtext(part))
        else:dst.append(part)
def frac(top,bottom):
    z=el('m:f')
    for k,v in zip(('num','den'),[top,bottom]):
        a=el('m:'+k);items(a,v);z.append(a)
    return z
def idx(base,b='i'):
    z=el('m:sSub')
    for k,v in [('e',base),('sub',b)]:
        a=el('m:'+k);a.append(mtext(v));z.append(a)
    return z
def equation(bits):
    f=doc.add_paragraph();f.alignment=ALIGN.CENTER;f.paragraph_format.keep_together=True
    q=el('m:oMath');items(q,bits);f._p.append(q)
def table(label,head,values,widths,left=(0,),tight=False):
    p(label,'Legend',True)
    assert len(widths)==len(head)
    allv=[head,*values];tbl=doc.add_table(rows=len(allv),cols=len(head));tbl.alignment=TA.CENTER;tbl.autofit=False
    prop=tbl._tbl.tblPr;edge=el('w:tblBorders')
    for k in ('top','bottom','left','right','insideH','insideV'):
        v=el('w:'+k)
        for att,t in dict(val='single',sz='5',color='D9D9D9').items():v.set(qn('w:'+att),t)
        edge.append(v)
    prop.append(edge)
    mar=el('w:tblCellMar')
    for key,v in [('top',42 if tight else 54),('bottom',42 if tight else 54),('left',75),('right',75)]:
        e=el('w:'+key);e.set(qn('w:w'),str(v));e.set(qn('w:type'),'dxa');mar.append(e)
    prop.append(mar)
    for col,w in zip(tbl.columns,widths):col.width=Inches(6.48*w/sum(widths))
    for j,(row,vals) in enumerate(zip(tbl.rows,allv)):
        assert len(vals)==len(widths)
        pr=row._tr.get_or_add_trPr();pr.append(el('w:cantSplit'))
        if not j:pr.append(el('w:tblHeader'))
        for i,(c,v,w) in enumerate(zip(row.cells,vals,widths)):
            c.width=Inches(6.48*w/sum(widths));c.vertical_alignment=VA.CENTER
            line=c.paragraphs[0];line.style='Data';line.alignment=ALIGN.LEFT if i in left else ALIGN.RIGHT
            line.paragraph_format.keep_with_next=(j==0)
            a=line.add_run(str(v));a.bold=(j==0)
            if not j:
                shade=el('w:shd');shade.set(qn('w:fill'),'E4EBF1');c._tc.get_or_add_tcPr().append(shade)
            if i==0 and j:
                z=el('w:trHeight');z.set(qn('w:val'),'295' if tight else '324');z.set(qn('w:hRule'),'atLeast');pr.append(z)
    return tbl
def introduction():
    p('面向细长缺陷的钢材表面缺陷轻量化检测方法研究','Title',True)
    if (Q/'summary.json').exists():
        e=read(Q/'summary.json')['tables']['mirror']['means']
        summary=f"在外部钢材正样本上，忽略类别时，原版和完整方法的细长定位 AP 分别为 {num(e['r0']['slender_ap'],4)}% 和 {num(e['gain']['slender_ap'],4)}%。"
    else:summary='外部钢材数据采用固定权重进行忽略类别的定位评估。'
    p('摘要　细长缺陷的短轴跨度有限，几像素的偏移便会明显降低检测框的交并比。本文在轻量学生检测器上引入短轴窄条净重叠收益解码。局部预测头估计移动两条平行边的收益，保留不移动的选项，并重估候选质量。相对原版 YOLO11n，完整方法在 NEU 和 GC10 开发验证中的细长 AP50–95 分别提高 3.584 和 14.000 个百分点，参数等价量与估算运算量均降低约 26%。GC10 的增益约九成来自焊缝线。'+summary+'两套开发划分上的精度与模型规模取得较好平衡，跨数据源直接迁移仍有明显局限。')
    p('关键词　钢材表面缺陷，细长目标，轻量化检测，定位质量，跨域评估')
    hd('1　研究问题与设计依据')
    p('钢材图像中的划痕、夹杂等缺陷可以呈细长形态。同一类别也包含形态差异较大的目标。单独报告划痕类精度，难以说明检测器对其他细长目标的适用性。本文依据标注框的长短比划分细长组，分别评价形状、类别与工艺标记的影响。')
    p('TAD-YOLO11n 通过多尺度特征增强处理弱纹理和细长钢材目标。[[tad]]通用检测方法 SABL 对各边界分别定位。[[sab]]IoU-Net 预测定位置信度，并以此精修边界框。[[iou]]本文关注已有候选框的局部决策。沿短轴向内或向外移动两端时，预计能增加多少交并比，何时应保留原位？')
    p('设两个同尺寸矩形仅沿跨度为 w 的方向平移 δ 个像素，且 0 ≤ δ < w。此时交并比为')
    equation(['IoU = ',frac(['w − δ'],['w + δ']), '     (1)'])
    p('偏移 2 像素时，跨度 20 像素的交并比为 0.818，跨度 100 像素时为 0.961。同一相对偏移对应相同交并比。短轴优先的依据是同一绝对像素偏移造成的损失不同。')
    hd('2　短轴窄条净重叠收益解码')
    sub('2.1　从面积变化构造监督')
    p('令 B 为裁至有效画幅的候选框，G 为同类真值中与其交并比最大的框。A、I、U 依次为 B 的面积、两框交集面积与并集面积，J 为原交并比。固定长轴，在短轴两端向内、向外各划分五条窄带。每条带的宽度等于短轴跨度的 4%。记第 i 条窄带被 G 覆盖的面积比例为 hᵢ，动作系数 sᵢ 依次可取 0.04、−0.04 或 0，分别表示添加、去除或不变。')
    equation([idx('v'),' = ',frac(['A'],['U']),' [(1 + J)',idx('h'),' − J],      ',idx('d'),' = ',frac(['A'],['U']),' (1 − ',idx('h'),')     (2)'])
    p('两侧条带互不重叠时，交集的增量为各带有符号面积与覆盖比例乘积之和，并集的增量为剩余部分之和。代入新旧交并比之差得到')
    equation(['ΔJ = ',frac([idx('∑'),idx('s'),idx('v')],['1 + ',idx('∑'),idx('s'),idx('d')]),'     (3)'])
    p('式（3）对应离散动作尚未再次裁边时的精确几何关系。8,192 组随机框各枚举 121 种动作，与直接计算相比最大绝对误差约为 1.56 × 10⁻¹⁵。推理使用预测值，同时还会加权平均动作并裁边，实际交并比可能下降。')
    fig=doc.add_paragraph()
    fig.alignment=ALIGN.CENTER
    fig.paragraph_format.keep_with_next=True
    fig.paragraph_format.space_after=Pt(0)
    im=fig.add_run().add_picture(str(Q/'双边动作示例.png'),width=Inches(6.1))
    im._inline.docPr.set('descr','几何算例。上侧内收 12%，下侧外扩 8% 时，交并比由 0.7388 提高到 0.9000。')
    cap=p('图 1　两条边同时移动的几何算例与净收益','Legend',True)
    cap.paragraph_format.space_before=Pt(1)
    small('圆点为原位。星形标记为在真值已知时扣除移动成本后收益最大的动作，原框的 IoU 从 0.7388 增至 0.9000。正值代表向外。该图用于说明监督量，未使用检测结果。')
    sub('2.2　局部取样、位移与排序')
    p('从分类峰值最高的 64 个空间位置取候选。每个候选沿长方向布置 23 条截线，每条沿短方向采样输入首通道的 41 个点。逐线归一化后计算局部强度分布、相邻截线变化和一、二阶差分。两端共享投影网络，层宽依次为 346、112、80 和 23，输出条带监督量、原交并比估计、命中质量与细长概率。')
    p('每端在跨度的 ±20% 范围内取 11 种动作。对 121 个组合，从预测收益中扣除归一化位移绝对值之和的 0.04 倍。取正部的四次方为权重，原位另加 0.01 的四次方，求加权平均位移。若所有移动净收益均非正，则保留裁后的原位。长短比和原置信度共同限制位移幅度。')
    p('原置信度还参与局部特征构造及质量重标定。对真实折外候选，质量监督取 IoU 达到 0.50 的指示值与十个阈值平均命中率的加权和，权重分别为 0.35 和 0.65。先用质量因子调整分类分数，再按细长概率提高赔率。最后执行一次多标签非极大值抑制。位置和排序的作用通过独立控制进行比较。')
def development():
    hd('3　实验设计与开发验证')
    p('NEU-DET 提供六类表面缺陷的检测标注。[[neu]]GC10-DET 包含十类目标，其中焊缝线来自换卷焊接工艺，原论文明确区分了这类工艺标记与实际缺陷。[[gc]]本文使用本地既定划分，主导类分别取划痕和焊缝线。两个数据集采用相同的方法与超参数，分别拟合权重。')
    table('表 1　开发数据的组成',['数据集','训练图','验证图','验证框','细长框','去主导类细长框'],
          [['NEU','1,296','144','331','64','30'],['GC10','1,840','230','349','66','23']],[13,11,11,11,12,20])
    p('原版 YOLO11n 记作 R0。用同编号训练 100 轮的 R0 作为教师和初始化来源，对 27 个卷积层执行深度分解与逐点混合，配合 P4 长跨度编码和 60 轮特征迁移恢复得到轻量学生 S。D3 在冻结的 S 上增加本文局部头。另列较早开发的剖面网络与树模型 U1 作为内部强对照。')
    p('局部头从训练集按来源划分的三折留出候选学习，另对每个训练标注生成四个扰动窗。扰动窗仅监督条带预测。NEU 有 74,642 个真实候选、12,072 个扰动窗，GC10 分别有 70,657 个和 11,392 个。采用 AdamW，批量 768，学习率由 0.002 余弦下降到 0.00012，固定训练 24 轮，使用末轮。训练阶段另需教师、恢复和折外检测，部署时仅需一个检测器及局部头。')
    p('以原图真值框长短比至少为 4 定义细长目标。按同类一对一匹配，在 0.50 至 0.95 共十个 IoU 阈值下计算 AP。细长 AP 按组内各类标注数加权，全类 mAP 对类别等权。分组评价优先匹配本组，忽略与组外真值的匹配。AP 收集分数下限为 0.001。')
    p('NEU 原版使用训练编号 42 至 46，其余为 42 至 44。固定按全类指标选最佳轮，另列末轮。对 NEU 的 144 个图像来源和 GC10 的 127 个卷材分别进行 5,000 次配对重采，并在每次抽样时独立重采两边的训练编号，给出差值的联合 95% 区间。开发集已被反复使用，区间未涵盖多轮方法筛选造成的全部不确定性。')
    p('预设要求完整模型相对 R0 的细长 AP 至少提高本库 R0 的一个训练间样本标准差，联合区间下界为正，全类均值不降，参数与运算量各降低至少 25%。相对 S，细长指标采用相同幅度和区间标准，全类最多下降 0.5 点。GC10 另要求去焊缝线的细长均值高于 R0。')
    vals=[]
    scores={}
    for ds in ('neu','gc10'):
        rec=read(G/ds/'best.json');scores[ds]=rec['comparisons']
        for key,name in [('r0','R0'),('student','S'),('full','D3'),('unified','U1')]:
            a=rec['reads'][key]['mean']['groups']
            vals.append([ds.upper(),name,*map(num,[a['all']['macro_ap50'],a['all']['macro_ap'],a['slender']['weighted_ap'],a['slender']['without_dominant'],a['other']['weighted_ap']])])
    table('表 2　开发验证结果（%）',['数据集','模型','mAP50','全类','细长','去主导类细长','非细长'],vals,[12,10,12,11,11,20,12],(0,1))
    small('除 mAP50 外，均在 IoU 0.50–0.95 下计算。非细长 AP 按组内各类标注数加权。')
    vals=[]
    for ds in ('neu','gc10'):
        for a,n in [('r0','R0'),('student','S')]:
            q=scores[ds][a]
            vals.append([ds.upper(),'D3 − '+n,contrast(q['slender']),contrast(q['all'])])
    table('表 3　开发验证差值与联合 95% 区间（百分点）',['数据集','比较','细长 AP 差值及区间','全类 mAP 差值及区间'],vals,[12,14,33,33],(0,1))
    p('D3 在两套开发划分上的细长增量均超过相应 R0 的训练间样本标准差 1.125 和 1.348 点。末轮相对 R0 的增量为 3.510 和 13.461 点。GC10 末轮 D3 相对 S 的差值为 3.092 点，区间为 [−0.487, 6.125]，表明该增量对选轮有一定敏感性。NEU 非细长 AP 下降 1.010 点，全类变化区间也包含零。')
    sub('3.1　工艺标记对结果的影响')
    p('GC10 的细长 AP 相对 R0 提高 14.000 点。其中从 R0 到 S 提高 10.891 点，从 S 到 D3 提高 3.109 点。另按标注构成分解，焊缝线占 43 / 66 个框，贡献 12.658 点，占增量的 90.4%。两种分解分别回答模型部件和类别构成的问题，不能交叉相加。')
    p('去掉焊缝线后，细长 AP 从 11.143% 提高到 14.993%，差值 3.850 点，区间为 [−1.925, 8.678]。余下 23 个框仅来自 22 张图和 18 个卷材。230 张验证图中有 210 张的卷材标识也见于训练。未见卷材只有两个非焊缝细长框，三种方法在三个编号下均未在固定工作点命中。')
    p('进一步按类分解，油斑与水斑合计仅 8 个框，却分别贡献 1.448 和 2.424 点。将其余 15 个框对应的类别重新加权，D3 对 R0 的差值为 −0.034 点。这个事后诊断说明去焊缝后仍有明显的类别集中现象。长短比衡量的是标注矩形的形状，细长斑点也会入组，不能据此推断所有线状缺陷都得到改善。')
    sub('3.2　固定置信度和误报预算')
    table('表 4　非焊缝细长框的命中数（GC10）',['方法','编号 42','编号 43','编号 44','平均召回（%）','三次均漏检'],
       [[v['arm'],v['hit42'],v['hit43'],v['hit44'],num(v['recall_pct'],2),v['never']] for v in rows('dev_object_counts') if v['dataset']=='gc10' and v['group']=='residual' and v['iou']=='50'],[10,12,12,12,20,15])
    small('固定置信度 0.25、IoU 0.50。在全部类别先做同类一对一匹配，同一标注在不同编号下重复观察。')
    p('D3 与 S 每次命中总数相同。逐框比较可见一个目标的命中次数增加，一个减少，余下 21 个不变。D3 在 IoU 0.75 下的平均召回为 23.19%，与 R0 持平。由此看，AP 的点估计改善没有在固定工作点转化为相对 S 更高的非焊缝检出总量。')
    p('对整体细长组，置信度 0.25、IoU 0.50 下，D3 相对 R0 的 NEU 召回从 88.44% 升至 90.10%，每图误报从 0.775 增至 1.023。GC10 的召回从 70.71% 升至 75.25%，每图误报从 0.422 增至 0.445。若将误报限制在每图 0.25 个，细长可达召回分别从 84.69% 升至 86.46% 和从 69.70% 升至 75.25%，但 NEU 全体可达召回从 68.58% 降至 66.06%。')
    hd('4　机制对照与轻量化代价')
    vals=[]
    for a,n in [('clip','仅裁边'),('position','仅改位置'),('score','仅重排分数'),('no_cost','去形状代价'),('blind','去灰度信息'),('absolute','预测绝对 IoU'),('direct','直接回归边界'),('unified','已有方法 U1')]:
        vals.append([n]+[contrast(scores[d][a]['slender']) for d in ('neu','gc10')])
    table('表 5　D3 减各对照的细长 AP 差值与联合 95% 区间（百分点）',['对照','NEU','GC10'],vals,[23,33,33],tight=True)
    small('去灰度信息、预测绝对 IoU 与直接回归边界均分别重拟合局部头。前四项共用完整头的参数。')
    p('仅重排分数已能取得多数增量。直接回归边界在两套开发划分上的均值都略高于 D3。相关差值区间均跨零，因此证据支持完整方法相对 S 的总体增益，尚不足以确认条带分式在 AP 上优于同容量的直接回归。')
def same_forward():
    sub('4.1　固定候选的条件定位')
    p('为区分排序和定位，固定同一次前向中 S 已按置信度 0.25、IoU 0.30 匹配的同类候选，仅替换坐标。未进入前 64 个位置的匹配保留原框，不重新排序或抑制。以同编号配对重采，比较细长组的平均 IoU。')
    if not (Q/'paired_gc10.json').exists():
        if not PREVIEW:raise ValueError('Paired results are required')
        return
    vals=[];gaps=[];strict=True
    for ds in ('neu','gc10'):
        info=read(Q/f'paired_{ds}.json');strict &= info['exact_replay']
        gaps.append(max(abs(x['value']) for x in info['delta_from_archive'].values()))
        group=info['fixed']['slender']
        for a,n in [('clip','仅裁边'),('direct','直接回归')]:
            x=group['comparisons'][a]
            vals.append([ds.upper(),n,' / '.join(map(str,group['per_run']['matched'])),num(group['means']['full']['iou'],4),
                       plus(x['full_minus_control']['iou'],4)+' '+inter(x['interval']['iou'],4)])
    table('表 6　固定位置的细长框平均 IoU 与配对差值',['数据集','对照','各次匹配数','D3','差值与 95% 区间'],vals,[13,14,18,11,34],(0,1))
    p(('两路输出与开发存档逐值相同。' if strict else '同次前向的部分输出与历史存档未能逐值对应。两库五项 AP 差值相对正式读出的最大绝对偏差为 '+num(max(gaps),5)+' 点。')+'以上统计仅覆盖学生能够匹配的候选，对原先的漏检没有直接解释力。')
def timing():
    sub('4.2　参数、运算量与实测速度')
    p('局部头新增 49,767 个可训练参数。计入 4,696 个缓冲标量和 256 个保守计数标量后，NEU 和 GC10 的总参数等价量分别为 1,918,433 和 1,919,213，较 R0 下降 25.96% 和 25.95%。640 方图未融合估算算术操作量为 4.807 G 和 4.811 G，下降 26.10% 和 26.09%。')
    timing=rows('dev_speed')
    def item(d,a):return next(x for x in timing if x['dataset']==d and x['arm']==a and x['input']=='square' and x['precision']=='fp16')
    vals=[]
    for a in ('R0','S','D3','U1'):
        vals.append([a]+[num(item(ds,a)[k]) for ds in ('neu','gc10') for k in ('p50_ms','p95_ms','slender_AP')])
    table('表 7　同一 640 方图、批量 1、混合精度下的延迟与细长 AP',['模型','NEU P50','P95','AP（%）','GC10 P50','P95','AP（%）'],vals,[10,14,9,13,15,9,13])
    small('延迟单位为毫秒。每套数据各三列依次为中位延迟、P95 延迟和相同推理设置的细长 AP。')
    p('使用 RTX 5060 Laptop 和相同 CUDA 图后端。从内存图像计时至原图坐标输出。每个编号预热 24 次、交错测量 144 张训练图，表中给出三个编号各项统计量的中位数。D3 比 U1 快，但比 R0 慢约 0.42–0.43 毫秒。主表采用原检测画幅的批量 8、FP32 推理，精度与本表有所不同。')
def external():
    hd('5　外部钢材图像的直接迁移')
    p('使用 Severstal 竞赛的公开带标注图像，冻结三组 GC10 权重，直接评估跨数据源定位。[[sev]]采用固定版本镜像中的全部 6,666 张带标注正图。[[mirror]]逐文件及解码像素核验未发现与本项目开发图像完全重复的样本。外部卷材身份未知，不能排除来源相关。竞赛隐藏测试集未参与评估。')
    p('外部原图为 1,600 × 256。窗口宽 512，高 256，横向起点为 0、384、768、1,088。每窗线性映射至 2,048 × 1,000，再缩至 640 × 313 的有效区域。先做原检测器的十类抑制，再恢复原图坐标，按 IoU 0.50 跨窗合并。每幅图需四次前向。外部四类标注合并为一个缺陷类，不评估类别迁移。')
    p('镜像标注含 18,495 个框。按原始 CSV 解码逐类掩膜，以 8 连通区域构造外接框后得到 19,958 个框。镜像框取整后均能对应，另有 1,463 个框在 427 张图中缺失。保留镜像主表，并以相同预测重算全部掩膜框。连通区域不一定对应独立物理缺陷。')
    if not (Q/'summary.json').exists():
        if not PREVIEW:raise ValueError('External results are required')
        return
    ext=read(Q/'summary.json')['tables']
    vals=[];deltas=[]
    for label,n in [('mirror','镜像'),('rle','掩膜')]:
        m=ext[label]['means']
        for a,name in [('r0','R0'),('student','S'),('gain','D3')]:
            vals.append([n,name]+[num(m[a][k],4) for k in ('all_ap','slender_ap','slender_project_ap','slender_recall','fp_per_positive_image')])
        for k in ('D3-R0','D3-S'):
            z=ext[label]['contrasts'][k]['slender']
            deltas.append([n,k.replace('-',' − '),plus(z['difference'],4),inter(z['image95'],4),inter(z['joint95'],4)])
    table('表 8　外部正图的二值定位结果',['标注','模型','全体 AP','细长 AP','细长复算','细长召回','每图误报'],vals,[9,9,13,13,14,14,14],(0,1))
    small('AP 和召回为 %，误报为每张正图的个数。固定置信度 0.25、IoU 0.50。镜像有 7,611 个细长框，掩膜有 8,141 个。细长复算列在最大召回处将精度落零，并忽略匹配组外标注的预测。')
    table('表 9　外部细长 AP 差值与两类 95% 区间（百分点）',['标注','比较','差值','图像重采','图像与编号联合'],deltas,[10,14,12,27,27],(0,1))
    p('按整幅原图同步重采 5,000 次，固定三次训练取均值得到图像区间，另独立重采双方训练编号得到联合区间。外部主表以原程序在最大召回后向零精度线性插值，低召回时可能高估 AP，故并列复算。外部公开数据未用于拟合。调试阶段曾检查原版和学生的少量前缀，程序与权重摘要在执行中补录。')
    z=ext['mirror']['contrasts']['D3-R0']['slender']
    w=ext['mirror']['contrasts']['D3-S']['slender']
    word={'positive':'两个区间均支持细长 AP 提高','uncertain':'未得到两个区间同时支持的细长 AP 提升','negative':'两个区间均提示细长 AP 下降'}
    p('相对原版，'+word[z['finding']]+'。相对轻量学生，'+word[w['finding']]+'。两套标注下的绝对定位精度都很低，不能从该实验推出外部多类识别或产线可用性。')
    limits=read(Q/'limits_summary.json')['gain']['rates']
    ops=rows('external_strata')
    def get(a,rule):return next(r for r in ops if r['group']=='thin' and r['seed']=='mean' and r['method']==a and r['iou']=='0.5' and r['rule']==rule)
    p('原掩膜细长区域中，7,612 个能完整落在某个窗口内，182 个无法由单窗达到 IoU 0.50。即便对可完整容纳的区域，允许任一已保存预测同时覆盖多个标注，D3 在 IoU 0.50 下的覆盖率也仅为 '+num(limits['entire']['coverage50'],2)+'%。窗宽限制只能解释部分漏检。')
    p('GC10 的 66 个细长框中 51 个为横向，外部 8,141 个细长框中 7,323 个为纵向。按原掩膜框先做全体一对一匹配，在每张正图误报数不超过 0.25 时，R0、S 与 D3 对细长框的可达召回依次为 '+'、'.join(num(get(a,'fp_0.25')['recall'],2)+'%' for a in ('R0','S','D3'))+'。方向、缺陷类型和标注粒度同时变化，现有实验不能单独确定低召回的成因。')
    hd('6　结论')
    p('本文将细长框两侧的位移选择写成相对原框的重叠收益估计，并在一个轻量学生上结合质量排序。相对原版，两套开发划分的细长 AP 提高，参数等价量和估算运算量同时降低。GC10 的主要增量来自工艺标记，去除焊缝线后只有均值改善。当前证据未表明该解码在 AP 上优于直接回归，也未显示相对原版的实际加速。')
    p('外部直接迁移暴露出定位覆盖不足。后续若要检验真实缺陷的同任务泛化，应在模型和测量规则冻结后，使用按卷材隔离、包含正常表面且类别定义一致的新样本，并在相同误报预算下报告检出率。')
def save(target):
    tmp=DRAFT/'native.docx';doc.save(tmp)
    assert len(set(notes))==len(notes)
    for j,key in enumerate(notes):
        new=DRAFT/f'step_{j}.docx';text,title,url=SOURCES[key]
        insert_note(str(tmp),str(new),'footnote','[['+key+']]',text,link_text=title,link_url=url)
        tmp=new
    target.write_bytes(tmp.read_bytes())
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        main=z.read('word/document.xml').decode()
        assert '[[' not in main and main.count('<m:oMath>')==3
        assert main.count('<w:footnoteReference ')==len(notes)
        links=z.read('word/_rels/footnotes.xml.rels').decode()
        assert all(SOURCES[key][-1] in links for key in notes)
    print(target.name,target.stat().st_size,len(notes))
if __name__=='__main__':
    PREVIEW='preview' in sys.argv
    DRAFT.mkdir(exist_ok=True,parents=True)
    configure();introduction();development();same_forward();timing();external()
    save(DRAFT/('preview.docx' if PREVIEW else 'paper.docx'))

