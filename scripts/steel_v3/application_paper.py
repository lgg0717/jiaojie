"""Build parallel Word and GitHub editions exclusively from saved D3 tables."""
import zipfile
from lxml import etree as ET

import manuscript as w
from manuscript import (Q, G, p, hd, sub, table, small, equation, frac, idx,
                        rows, read, num, plus, inter, contrast, Inches, ALIGN, Pt)

TITLE = '面向细长钢材缺陷的短轴窄条净重叠收益解码'
SUBTITLE = '基于 NEU-DET 和 GC10-DET 的轻量化检测实证研究'
DATA = ('neu', 'gc10')
ARM = [('r0','R0'),('student','S'),('full','D3'),('unified','U1')]
EXTRA = {
    'border': ('Han Qiu et al., “BorderDet: Border Feature for Dense Object Detection,” arXiv:2007.11056, 2020, sec. 3.',
               'BorderDet: Border Feature for Dense Object Detection','https://arxiv.org/abs/2007.11056'),
    'gfl': ('Xiang Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” arXiv:2006.04388, 2020, sec. 3.',
            'Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection','https://arxiv.org/abs/2006.04388')
}
w.SOURCES.update(EXTRA)
for key,(label,title,url) in list(w.SOURCES.items()):
    w.SOURCES[key] = (label.replace('sec. 3.', '§\u00a03.'),title,url)
w.SOURCES['mirror'] = (*w.SOURCES['mirror'][:2], 'https://huggingface.co/datasets/rohanath/severstal-steel-detection/tree/65ba215610355a087673967cba9b36c48cad0aad')
w.DRAFT = w.DRAFT/'application'
w.PREVIEW = False
w.configure()
w.doc.core_properties.title = TITLE
w.doc.core_properties.subject = SUBTITLE
w.doc.core_properties.comments = ''
w.doc.core_properties.keywords = '钢材表面缺陷, 细长目标, 轻量化检测, D3'
best = {d:read(G/d/'best.json') for d in DATA}
scores = {d:best[d]['comparisons'] for d in DATA}
ext = read(Q/'summary.json')['tables']
for d in DATA:
    assert read(G/d/'formal.json')['decision']['accepted']

def opening():
    p(TITLE,'Title',True)
    st = p(SUBTITLE,'Legend',True)
    st.runs[0].font.size = Pt(12)
    st.paragraph_format.space_after = Pt(13)
    p('摘要　钢材表面细长缺陷的检测框沿短轴偏移少量像素，便可能显著损失重叠面积。本文在轻量化 YOLO11n 学生上构建短轴窄条净重叠收益解码方法（D3）。局部预测头估计两边移动引起的交、并面积变化，联合选择位移，保留原位选项，并结合命中质量与细长概率调整排序。以标注框长短比至少为 4 定义细长组。在 NEU-DET 和 GC10-DET 开发验证集上，D3 相对原版的细长 AP50–95 分别提高 3.584 和 14.000 个百分点，相对同一轻量学生提高 3.221 和 3.109 个百分点。全类 mAP 均值均提高，参数等价量和估算运算量各下降约 26%。直接边界回归对照的均值略高于 D3，GC10 增量主要来自焊缝线。外部 Severstal 正图上的细长 AP 仅为 0.5275%，与原版的差值区间包含零。现有证据支持两套开发划分上完整系统的改进。')
    p('关键词　钢材表面缺陷，细长目标，轻量化检测，边界定位，候选排序')
    hd('1　引言')
    p('钢材划痕、夹杂和斑点的标注框都可能呈细长形状。按缺陷类别汇总精度会混合不同几何难度的目标。本文从标注框的长短比出发，检验两件事。压缩检测器后，细长组精度能否在全类均值不降的条件下提高？固定轻量检测器后，局部解码与排序还能带来多少增量？')
    p('将矩形沿宽为 w 的方向平移 δ（0 ≤ δ < w），新旧框的交并比（IoU）为')
    equation(['IoU = ',frac(['w − δ'],['w + δ']), '     (1)'])
    p('偏移 2 像素时，跨度 20 像素对应的 IoU 为 0.818，跨度 100 像素时为 0.961。给定相对位移，两轴的损失相同。这里优先处理短轴，依据是相同绝对像素误差引起的损失不同。NEU 训练图中细长标注的短轴中位数为 25 像素。')
    sub('1.1　相关工作与研究切入点')
    p('在钢材检测中，TAD-YOLO11n 结合轻量设计与多尺度特征增强。[[tad]]通用检测方法 SABL 对各边分桶定位。[[sab]]BorderDet 提取边界特征。[[border]]IoU-Net 估计定位置信度并精修边界框。[[iou]]GFL 将定位质量纳入分类表示，同时学习边界分布。[[gfl]]')
    p('本文将一次短轴调整表示成相对于保留原框的收益。两侧窄条共用同一原框的面积基准，同时参与边界决策。实验以相同学生权重为起点，分别考察完整方法、仅调整分数和直接回归边界三种处理，以区分系统增量与单项机制证据。上述文献用于说明技术背景，未在本地按同一协议重训。')

def method():
    hd('2　短轴窄条净重叠收益解码')
    sub('2.1　用交并面积变化构造监督')
    p('将候选框裁至有效画幅得到 B。在同类真值中取与 B 的 IoU 最大者 G。令 A 为 B 的面积，I 和 U 分别为交、并面积，J = I/U。固定长轴，在短轴两端各向内、向外划分五条窄带。每条宽度为短轴跨度的 4%。令 hᵢ 表示第 i 条窄带被 G 覆盖的面积比例。动作系数 sᵢ 取 0.04、−0.04 或 0，分别表示添加、去除或不变。定义')
    equation([idx('v'),' = ',frac(['A'],['U']),' [(1 + J)',idx('h'),' − J],      ',idx('d'),' = ',frac(['A'],['U']),' (1 − ',idx('h'),')     (2)'])
    p('一次动作内各条带互不重叠。交面积变化为 A∑ᵢsᵢhᵢ，并面积变化为 A∑ᵢsᵢ(1 − hᵢ)。代入新旧 IoU 之差得到')
    equation(['ΔJ = ',frac([idx('∑'),idx('s'),idx('v')],['1 + ',idx('∑'),idx('s'),idx('d')]),'     (3)'])
    p('例如，仅向外增加一条窄带时，只有 hᵢ > J/(1 + J) 才会提高 IoU。当原框的 J 为 0.8 时，新增窄带的真值覆盖率需超过 4/9。两端共同移动时，式（3）同时计入并面积的变化。')
    p('对 8,192 组随机框各枚举 121 个动作，式（3）与直接计算的最大绝对误差为 1.56 × 10⁻¹⁵。这一恒等式适用于再次裁边前的网格动作。推理用网络估计代替真值，还要平均动作并裁边，实际 IoU 仍可能下降。')
    fig=w.doc.add_paragraph()
    fig.alignment=ALIGN.CENTER
    fig.paragraph_format.keep_with_next=True
    fig.paragraph_format.space_after=Pt(0)
    im=fig.add_run().add_picture(str(Q/'双边动作示例.png'),width=Inches(6.1))
    im._inline.docPr.set('descr','几何算例。上侧内收 12%，下侧外扩 8%，交并比从 0.7388 提高到 0.9000。')
    p('图 1　短轴两端同时移动的几何算例','Legend',True)
    small('圆点为原位，星形为已知真值时扣除移动成本后收益最大的动作。向外为正。示例中 IoU 由 0.7388 提高到 0.9000。该图说明监督量的构造，未使用检测输出。')
    sub('2.2　局部采样与保留原位的决策')
    p('在非极大值抑制（NMS）之前，选择类别分数峰值最高的 64 个空间位置。对每个候选沿长轴布置 23 条截线，每条沿短轴采样输入首通道的 41 个点。逐线归一化后提取强度分布、相邻截线变化和一、二阶差分，并加入边距、尺度、长短比和置信度。两端共享层宽为 346、112、80、23 的投影网络。每端输出 10 个 vᵢ、10 个 dᵢ、参照 IoU、命中质量及细长概率的预测。')
    p('每端在短轴跨度的 ±20% 内以 4% 为步长取 11 种位移。对 121 个组合分别计算预测收益，再扣除两端相对位移绝对值之和的 0.04 倍。以净收益正部的四次方为权重求平均位移，原位额外赋予 0.01 的四次方权重。所有移动的净收益均非正时，保持裁后原位。')
    p('短轴跨度不超过 1 个输入像素或峰值 p 不超过 0.003 时保留原预测。对其余候选，记 g 为 (p − 0.003)/0.047 截至 [0, 1] 后的值。令 r 为裁边后长短比，将 (r − 1.5)/1.5 同样截至 [0, 1]，再与 g 相乘以缩放位移。学习位移只作用于短轴。')
    sub('2.3　命中质量与候选排序')
    p('质量目标 q 为 IoU 达到 0.50 的指示量与十个阈值平均命中率的加权和，两项权重分别为 0.35 和 0.65。形状目标为相应真值框的长短比是否达到 4。推理先用质量预测与峰值的比值调整每类原分，指数为 0.35g，乘数限于 [0.5, 2]。再将调整后分数的赔率乘以 1 + 2gπ，π 为预测的细长概率。分数用于排序。最终执行一次多标签 NMS，分数下限 0.001，IoU 阈值 0.70，每图最多保留 300 个框。')

def design():
    hd('3　实验设计')
    sub('3.1　数据划分与评价指标')
    p('NEU-DET 提供六类钢材表面缺陷的检测标注。[[neu]]GC10-DET 含十类目标，其中焊缝线来自换卷焊接工艺，原论文将它与实际缺陷区分。[[gc]]两库均沿用本地开发划分。按原图标注框长边与短边之比至少为 4 定义细长组。为检查主导类别的影响，分别排除 NEU 的划痕和 GC10 的焊缝线。')
    table('表 1　两套开发划分的样本数',['数据集','训练图','验证图','验证框','细长框','去主导类细长框'],
          [['NEU','1,296','144','331','64','30'],['GC10','1,840','230','349','66','23']],[13,11,11,11,12,20])
    p('按同类一对一匹配，在 0.50 至 0.95、步长 0.05 的十个 IoU 阈值计算平均精度（AP）。细长组优先匹配本组目标，忽略与组外真值匹配的预测，再以组内各类别真值数加权类别 AP。全类 mAP 对类别等权。除特别注明外，AP 和 mAP 均指上述十个阈值的均值。')
    sub('3.2　轻量学生与折外候选训练')
    p('原版 YOLO11n 记作 R0。采用 640 训练尺寸、批量 16、SGD 优化器训练 100 轮。以同编号 R0 的全类最佳权重为教师和初始化来源，使用 192 张训练图标定。对 27 个卷积层采用四个空间核与逐点混合，配合 P4 长跨度编码和 60 轮特征迁移恢复，得到轻量学生 S。D3 复用 S 的冻结权重，两库采用同一公式和结构，各自拟合局部头。另列早期剖面网络与树模型 U1 作为内部强对照。')
    p('在训练分区内，NEU 按图像、GC10 按卷材分为三折。筛查时，外层留出折不参与相应检测器和局部头的拟合。训练最终局部头时，汇集三个学生分别在留出折上生成的候选，另对每个训练标注生成四个扰动窗。NEU 使用 74,642 个真实候选和 12,072 个扰动窗，GC10 使用 70,657 个和 11,392 个。')
    p('真实候选均监督质量，同类 IoU 达 0.30 时另监督条带与细长概率。扰动窗只监督条带回归。对 vᵢ 及其余面积量和参照 IoU 分组计算均方误差，质量和形状采用权重为 0.45 和 0.25 的二元交叉熵。采用 AdamW，批量 768，学习率从 0.002 余弦下降到 0.00012，训练 24 轮，固定取末轮。教师、学生恢复、嵌套折外检测与局部头拟合均增加训练成本。')
    sub('3.3　比较准则与不确定性')
    p('NEU 的 R0 使用随机种子 42 至 46，GC10 的 R0 和两库候选均使用 42 至 44，下文以种子值作为训练编号。主表按全类指标选择最佳检测器检查点，另报末轮。每库内对两种方法同步重采来源，NEU 按 144 张图像、GC10 按 127 个卷材抽样。两侧训练编号独立重采，取 5,000 次差值的第 2.5 和第 97.5 百分位构成联合 95% 区间。差值均从未舍入结果计算。')
    p('预设要求 D3 相对 R0 和 S 的细长 AP 增量均不低于本库 R0 的一个样本标准差，且联合区间下界大于零。NEU 和 GC10 的标准差分别为 1.125、1.348 点。相对 R0，全类均值须不降，参数等价量与估算运算量各减少至少 25%。相对 S，全类均值最多下降 0.5 点。GC10 去焊缝细长均值还需高于 R0。')

def results():
    hd('4　双库开发验证结果')
    sub('4.1　完整系统与同轨迹学生')
    vals=[]
    for ds in DATA:
        for key,name in ARM:
            a=best[ds]['reads'][key]['mean']['groups']
            vals.append([ds.upper(),name,*map(num,[a['all']['macro_ap50'],a['all']['macro_ap'],a['slender']['weighted_ap'],a['slender']['without_dominant'],a['other']['weighted_ap']])])
    table('表 2　两套开发划分的检测精度（%）',['数据集','模型','mAP50','全类','细长','去主导类细长','非细长'],vals,[12,10,12,11,11,20,12],(0,1))
    small('mAP50 采用 IoU 0.50。全类列为宏平均 mAP50–95，其余三列为组内按类别标注数加权的 AP50–95。主导类分别为划痕和焊缝线。')
    vals=[]
    for ds in DATA:
        for a,n in [('r0','R0'),('student','S')]:
            q=scores[ds][a]
            vals.append([ds.upper(),'D3 − '+n,contrast(q['slender']),contrast(q['all'])])
    table('表 3　D3 相对原版和学生的差值及联合 95% 区间（百分点）',['数据集','比较','细长 AP 差值及区间','全类 mAP 差值及区间'],vals,[12,14,33,33],(0,1))
    p('两库均通过预设开发门槛。GC10 的 14.000 点细长增量中，从 R0 到 S 占 10.891 点，在同一学生上加入解码与排序又提高 3.109 点。NEU 的相应增量为 0.363 和 3.221 点。NEU 全类均值增加 0.346 点，但区间包含零，非细长 AP 下降 1.010 点。')
    p('改用末轮，D3 相对 R0 的细长 AP 在 NEU 和 GC10 分别提高 3.510 和 13.461 点。相对 S，两库末轮差值分别为 +3.745 [1.027, 6.433] 和 +3.092 [−0.487, 6.125] 点。GC10 末轮的区间包含零，显示增量的确定性对选轮敏感。')
    sub('4.2　去掉焊缝线后还有多少增益')
    p('GC10 的 66 个细长框中有 43 个焊缝线框。按类别标注数分解，焊缝线贡献 12.658 点，占 D3 相对 R0 总增量的 90.4%。类别贡献与模型部件贡献不能相加。')
    p('去掉焊缝线，细长 AP 从 11.143% 升至 14.993%，差值 +3.850 点，联合 95% 区间为 [−1.925, 8.678]。剩余 23 框来自 22 张图、18 个卷材。事后按类分解，油斑和水斑共 8 框贡献 3.872 点。只对其余 15 框涉及的类别重新加权时，差值为 −0.034 点。细长矩形也可能框住斑点，不能把该结果外推到所有线状缺陷。')
    table('表 4　GC10 去焊缝细长组的固定阈值命中数',['方法','编号 42','编号 43','编号 44','平均召回（%）','三次均漏检'],
       [[v['arm'],v['hit42'],v['hit43'],v['hit44'],num(v['recall_pct'],2),v['never']] for v in rows('dev_object_counts') if v['dataset']=='gc10' and v['group']=='residual' and v['iou']=='50'],[10,12,12,12,20,15])
    small('置信度 0.25、IoU 0.50。先对全部目标按类别一对一匹配，再统计同一组 23 框。')
    p('D3 和 S 在各编号上的命中总数相同。逐框看，一个目标命中次数增加，一个减少，其余 21 个不变。D3 有 13 框三次均未命中。对 NEU 作类似检查，去划痕后余 30 框，D3 相对 R0 的差值为 +4.301 点，区间 [−0.681, 9.325]。')
    sub('4.3　工作阈值与误报代价')
    p('固定置信度 0.25、IoU 0.50 时，从 R0 到 D3，NEU 细长召回由 88.44% 升至 90.10%，每图误报从 0.775 增至 1.023。GC10 细长召回由 70.71% 升至 75.25%，每图误报从 0.422 增至 0.445。')
    p('相同置信度下把 IoU 提至 0.75，NEU 全体召回从 58.49% 降至 58.11%，非细长召回从 56.40% 降至 54.93%。GC10 去焊缝细长召回由 S 的 24.64% 降至 D3 的 23.19%，与 R0 持平。另在 IoU 0.50、每图最多 0.25 个误报时，NEU 细长可达召回从 84.69% 升至 86.46%，全体可达召回从 68.58% 降至 66.06%。')

def controls():
    hd('5　机制对照与计算成本')
    sub('5.1　分离边界移动与候选排序')
    p('直接回归控制将两侧真值位移各自截至 ±20%，按相邻两桶分配标签，在 21 个位置上用交叉熵训练，取期望位移。其输入、参数规模、质量与形状监督均与完整方法一致。仅重排分数时保留原始坐标，仅改位置时保留原分。另省去式（3）的分母，或取消移动代价与原位权重并直接取最大收益动作。')
    vals=[]
    for a,n in [('direct','直接回归边界'),('score','仅重排分数'),('position','仅改位置'),('additive','仅累加分子'),('no_guard','直接取最大收益'),('clip','仅裁边'),('no_cost','去形状赔率'),('no_quality','去质量重标定'),('aspect','按长短比调分'),('blind','去灰度信息'),('exchange','交换采样轴'),('absolute','预测绝对 IoU'),('unified','早期方法 U1')]:
        vals.append([n]+[contrast(scores[d][a]['slender']) for d in DATA])
    table('表 5　D3 减各对照的细长 AP 差值及联合 95% 区间（百分点）',['对照','NEU','GC10'],vals,[23,33,33],tight=True)
    small('直接回归、去灰度、交换采样轴和预测绝对 IoU 各自重拟合局部头。除 U1 外，其他行共用完整头的权重。控制比较未做多重校正。')
    p('D3 减直接边界回归的差值为 −0.259 和 −0.435 点。只调整分数时，细长 AP 已达 54.521% 和 39.234%。去掉分母后，两库均值与 D3 的差距都小于 0.02 点。三类比较的联合区间均跨零。与 S 的比较支持整个解码和排序流程有增量，无法单独确认解析分式带来的优势。')
    p('交换采样轴时，仍按原短轴监督位移。D3 相对该控制在 NEU 高 1.671 点，在 GC10 低 0.174 点。短轴约束有明确的几何动机，但现有结果未显示一致的轴向优势。')
    sub('5.2　固定同一批候选后的定位变化')
    p('在同次前向中，固定 S 按置信度 0.25、IoU 0.30 匹配到的同类候选，仅替换坐标，不重新排序或抑制。未进入前 64 个位置的匹配保持原框。对相同训练编号配对重采，比较细长组的平均 IoU。')
    vals=[]
    for ds in DATA:
        info=read(Q/f'paired_{ds}.json')
        group=info['fixed']['slender']
        for a,n in [('clip','仅裁边'),('direct','直接回归')]:
            x=group['comparisons'][a]
            vals.append([ds.upper(),n,' / '.join(map(str,group['per_run']['matched'])),num(group['means']['full']['iou'],4),
                       plus(x['full_minus_control']['iou'],4)+' '+inter(x['interval']['iou'],4)])
    table('表 6　固定候选时的细长框平均 IoU 与配对差值',['数据集','对照','各次匹配数','D3','差值与 95% 区间'],vals,[13,14,18,11,34],(0,1))
    p('表 6 的四个区间均跨零。该分析只覆盖 S 已匹配的目标。补充重放时，D3 输出逐值复现，S 与历史存档未逐值一致，每个编号有 3 至 8 张图的框数不同。两库 D3 对 S 的细长 AP 增量与正式值的绝对偏差均小于 0.0001 点。主表保留原始记录。')
    sub('5.3　模型规模与端到端延迟')
    p('局部头增加 49,767 个可训练参数。另计 4,696 个缓冲标量与 256 个保守计数标量，D3 在 NEU 和 GC10 上的参数等价量分别为 1,918,433 和 1,919,213，较 R0 降低 25.96% 和 25.95%。640 方图未融合估算运算量为 4.807 G 和 4.811 G，分别下降 26.10% 和 26.09%。')
    speed=rows('dev_speed')
    def item(d,a):return next(x for x in speed if x['dataset']==d and x['arm']==a and x['input']=='square' and x['precision']=='fp16')
    vals=[[a]+[num(item(ds,a)[k]) for ds in DATA for k in ('p50_ms','p95_ms','slender_AP')] for a in ('R0','S','D3','U1')]
    table('表 7　640 方图、批量 1、混合精度下的端到端延迟与细长 AP',['模型','NEU P50','P95','AP（%）','GC10 P50','P95','AP（%）'],vals,[10,14,9,13,15,9,13])
    small('每库三列依次为中位延迟、95 分位延迟和相同推理设置的细长 AP。延迟单位为 ms。')
    p('在同一 RTX 5060 Laptop 和 CUDA 图后端上，从内存图像计时至原图坐标输出。每个编号预热 24 次，交错测量 144 张训练图。报告各编号对应统计量的中位数。D3 的中位延迟低于 U1，比 R0 高约 0.42 至 0.43 ms。表 2 使用原检测画幅、批量 8 和 FP32 推理，精度与本表分开报告。')

def external():
    hd('6　Severstal 跨数据源补充评估')
    sub('6.1　冻结权重与外部评价口径')
    p('选用 Severstal 钢材竞赛公开训练分区的带标注正图。[[sev]]固定版本镜像中有 6,666 张对应图像。[[mirror]]冻结 GC10 的 R0、S 和 D3，各用编号 42、43、44。外部数据未参与拟合、选轮或阈值选择。排错时查看过 R0 和 S 的少量输入及输出，执行中补录程序和权重摘要。该评估未使用官方隐藏测试集。')
    p('原图为 1,600 × 256。横向起点分别为 0、384、768、1,088，窗口尺寸 512 × 256。每窗映射到 2,048 × 1,000 后缩放至 640 × 313 的有效区域，每图共四次前向。先做窗内十类 NMS，恢复原图坐标后做 IoU 阈值 0.50 的跨窗类别无关抑制，不拼接截断框。四类外部标注合为一种，评价二值定位。该 AP 与开发集类别内 AP 不可横向比较。')
    p('镜像有 18,495 个框，其中 7,611 个为细长框。另对原始 CSV 的逐类掩膜取 8 连通区域外接框，得到 19,958 个框，其中 8,141 个为细长框。镜像在 427 张图上共少 1,463 框。镜像为主表口径，掩膜复核使用同一批预测。连通区域未必各自对应一个物理缺陷。')
    vals=[];deltas=[]
    for label,n in [('mirror','镜像'),('rle','掩膜')]:
        m=ext[label]['means']
        for a,name in [('r0','R0'),('student','S'),('gain','D3')]:
            vals.append([n,name]+[num(m[a][k],4) for k in ('all_ap','slender_ap','slender_project_ap','slender_recall','fp_per_positive_image')])
        for k in ('D3-R0','D3-S'):
            for metric,tag in [('all','全体'),('slender','细长')]:
                z=ext[label]['contrasts'][k][metric]
                deltas.append([n,k.replace('-',' − '),tag,plus(z['difference'],4),inter(z['image95'],4),inter(z['joint95'],4)])
    table('表 8　外部带标注正图上的二值定位结果',['标注','模型','全体 AP','细长 AP','细长复算','细长召回','每图误报'],vals,[9,9,13,13,14,14,14],(0,1))
    small('AP 和召回为 %。召回与每张正图误报数在置信度 0.25、IoU 0.50 下计算。细长复算列在最大召回处将精度落零，并忽略与组外标注匹配的预测。')
    sub('6.2　外部定位结果及敏感性')
    p('每个编号先在全体正图上计算 AP，再对三个编号取均值。整幅图像同步重采 5,000 次，固定编号均值获得图像区间，再独立重采双方训练编号获得联合区间。两种区间的下界均大于零才支持改善。')
    table('表 9　外部 AP 差值及两类 95% 区间（百分点）',['标注','比较','组别','差值','图像重采','联合重采'],deltas,[9,12,9,11,25,25],(0,1,2),True)
    p('镜像主表中，D3 相对 R0 的全体 AP 提高 0.2217 点，联合区间为 [0.0137, 0.4972]。细长 AP 提高 0.2049 点，图像区间为正，联合区间 [−0.0487, 0.5568] 包含零。按掩膜框复算时方向一致。D3 的镜像细长 AP 仅为 0.5275%。外部数据未能按预设准则确认细长组改善。')
    p('主表在最大召回之后向零精度线性插值，低召回下尾段面积会影响结果。若在最大召回处将精度落零，镜像全体 AP 的增量为 0.1181 点，联合区间 [−0.0378, 0.3321]。全体增量的区间判断也依赖积分口径。')
    limits=read(Q/'limits_summary.json')['gain']['rates']
    p('按掩膜框核算，182 个细长目标无法由任一单窗达到 IoU 0.50。其余目标中，7,612 个可由单窗完整容纳。即便在这组目标中允许同一预测覆盖多个标注，D3 在 IoU 0.50 下的覆盖率也只有 '+num(limits['entire']['coverage50'],2)+'%。四窗截断只能解释部分漏检。外部评估未纳入无缺陷负图，每张正图的误报数不能代表正常钢材的报警率。')

def closing():
    hd('7　讨论与局限性')
    p('机制归因。D3 将窄条收益、短轴约束、原位保留与排序组合在一个局部头内。相同容量的直接边界回归在 NEU 和 GC10 的细长 AP 均值分别高出 0.259 和 0.435 点，两项差值区间均跨零。仅重排分数也能取得大部分增量。因此，相对 S 的改善属于完整系统，解析分式的独立增益仍缺少证据。')
    p('目标构成。GC10 约九成细长增量来自焊缝线工艺标记。去除后仅余 23 框，均值提高 3.850 点，联合区间 [−1.925, 8.678] 跨零。230 张验证图中有 210 张的卷材也见于训练。未见卷材中只有两个非焊缝细长框，三种方法在三个编号下均未在表 4 的工作点命中。')
    p('验证独立性。两套验证集都经多轮方法开发。除 NEU 原版有五个编号外，候选模型均只有三个训练编号。重采样区间未覆盖此前方法筛选带来的全部不确定性。未使用官方测试集。Severstal 的标签体系、图像比例和样本组成均不同，且缺乏卷材编号，不能据此推断新卷材上的分类检测表现。')
    p('计算与检出代价。NEU 的中位延迟由 2.292 ms 增至 2.723 ms，GC10 由 2.352 ms 增至 2.775 ms。参数和算术操作量未计入全部访存及调度成本。固定置信度 0.25 时，NEU 在 IoU 0.75 下的全体召回有所下降。判断应用价值还需同时考虑工作阈值、检测框精度要求和误报预算。')
    hd('8　结论')
    p('相对原版 YOLO11n，D3 在两套开发划分上的参数等价量与估算运算量各降低约 26%，全类 mAP 均值均有提高。NEU 和 GC10 的细长 AP 分别提高 3.584 和 14.000 点。固定轻量学生后，局部解码与排序的增量分别为 3.221 和 3.109 点。现有结果支持该方法在这两套开发划分上的系统级收益。对非焊缝真实缺陷的稳定改善和外部细长定位仍需更充分的证据。')

def markdown(docx):
    """Convert the just-built native elements, keeping the equations editable in GitHub."""
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
        'm':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    with zipfile.ZipFile(docx) as z:
        xml=ET.fromstring(z.read('word/document.xml'))
    def get(t):return ''.join(t.xpath('.//w:t/text()',namespaces=ns))
    eqs=iter([r'\mathrm{IoU}=\frac{w-\delta}{w+\delta}\quad(1)',
              r'v_i=\frac{A}{U}[(1+J)h_i-J],\quad d_i=\frac{A}{U}(1-h_i)\quad(2)',
              r'\Delta J=\frac{\sum_i s_i v_i}{1+\sum_i s_i d_i}\quad(3)'])
    out=[];notes=[]
    for el in xml.find('w:body',ns):
        tag=ET.QName(el).localname
        if tag=='tbl':
            cells=[[get(c).replace('|',r'\|') for c in row.findall('w:tc',ns)] for row in el.findall('w:tr',ns)]
            fmt=[':---' if i==0 or cells[0][i] in ('组别','模型','对照','比较') else '---:' for i in range(len(cells[0]))]
            out.extend('| '+' | '.join(row)+' |' for row in [cells[0],fmt,*cells[1:]])
            out.append('')
        elif tag=='p':
            if el.find('.//m:oMath',ns) is not None:
                out.extend(['$$',next(eqs),'$$','']);continue
            if el.find('.//w:drawing',ns) is not None:
                out.extend(['![短轴两端窄条移动的几何算例](双边动作示例.png)','']);continue
            sty=el.xpath('w:pPr/w:pStyle/@w:val',namespaces=ns)
            style=sty[0] if sty else ''
            line=''
            for x in el.iter():
                if x.tag=='{'+ns['w']+'}t':line+=x.text or ''
                if x.tag=='{'+ns['w']+'}footnoteReference':
                    notes.append(w.notes[len(notes)])
                    line+=f'[^{len(notes)}]'
            if not line:continue
            line={'Title':'# ','Heading1':'## ','Heading2':'### '}.get(style,'')+line
            if style=='Legend':line='**'+line+'**'
            out.extend([line,''])
    assert notes==w.notes and next(eqs,None) is None
    for i,key in enumerate(notes,1):
        text,title,url=w.SOURCES[key]
        out.append(f'[^{i}]: '+text.replace(title,f'[{title}]({url})'))
    return '\n'.join(out)+'\n'

if __name__=='__main__':
    w.DRAFT.mkdir(exist_ok=True,parents=True)
    opening();method();design();results();controls();external();closing()
    # Keep the small comparison tables together with their captions.
    for tbl in w.doc.tables:
        for row in tbl.rows[:-1]:
            for cell in row.cells:
                cell.paragraphs[0].paragraph_format.keep_with_next=True
    dst=w.DRAFT/'paper.docx'
    w.save(dst)
    md=markdown(dst)
    assert md.count('## ' ) >= 8 and md.count('$$')==6
    (w.DRAFT/'paper.md').write_text(md,encoding='utf-8',newline='\n')
