"""Compare fine-interior residual structure of *all* intensity flags. Diagnostic only."""
from scripts.steel_v3 import severstal_overlap as S
from scripts.steel_v3.severstal_overlap import cv2, np, ROOT, P, Q, read, sha, write, gray, VIEWS
from scripts.steel_v3.severstal_summary import emit, table
from html import escape
from pathlib import Path
from functools import lru_cache
PROT=Q/'高相关图对复核约定.md'
def residual(z):
    a=z.astype(np.float64)
    v=(a-cv2.GaussianBlur(a,(0,0),2))[4:-4,4:-4].flatten()
    v-=v.mean()
    return v/max(1.e-9,np.linalg.norm(v))
@lru_cache(512)
def desc(p,x):
    zz=gray(ROOT/p)
    if x is not None:zz=zz[:,x:x+512]
    return cv2.resize(zz,(128,64),interpolation=cv2.INTER_AREA)
@lru_cache(1100)
def fine(p,x):
    return residual(desc(p,x))
def control():
    m=read(P/'manifest.json')['files'];v=[]
    for i in np.rint(np.linspace(0,len(m)-1,33)).astype(int):
        p=(P/'images'/m[i]['name']).relative_to(ROOT).as_posix()
        for x in VIEWS:
            z=desc(p,x)
            v.append(float(fine(p,x)@residual(.78*z+12.)))
    assert len(v)==165 and min(v)>.999999
    return dict(cases=len(v),minimum=min(v))
def local(p):
    assert (ROOT/p).is_file()
    assert p.startswith(('data/neu/images/train/','data/neu/images/val/','data/gc10/images/train/','data/gc10/images/valid/','runs/steel_v3/external/severstal_v1/images/'))
    return '../../../'+p
def thumb(p,view):
    link=escape(local(p),quote=True); name=escape(Path(p).name)
    if view=='full':body=f'<img alt="{name}" src="{link}">'
    else:
        left=int(view)
        body=f'<svg viewBox="{left} 0 512 256" aria-label="{name}" role="img"><image href="{link}" width="1600" height="256"/></svg>'
    return f'<figure><a href="{link}">{body}</a><figcaption>{name}</figcaption></figure>'
def main():
    cv2.setNumThreads(1)
    a=read(Q/'overlap.json');assert a['script']==sha(Path(S.__file__)) and a['threshold']==.95
    assert a['provenance']==sha(Q/'provenance.json')
    controls=control()
    datasets=[(d,v,r) for d,dd in a['by_dataset'].items() for v,r in dd['views'].items()]+[('within','full',a['within_external'])]
    assert len(datasets)==11
    stats=[];samples=[];flags=[];names={k:set() for k in ('gc10','neu','within')}
    crossing={k:set() for k in names}
    for d,v,r in datasets:
        x=None if v=='full' else int(v)
        highs=r['confirmed'];assert len(highs)==r['flagged']
        vals=[];q=set();t=set();zeros=0
        for w in highs:
            p,u=w['query'],w['reference'];q.add(p);t.add(u);names[d].add(p)
            a1,a2=fine(p,x),fine(u,None)
            z=float(a1@a2)
            zeros+=int(not np.any(a1) or not np.any(a2))
            assert -1.000001<=z<=1.000001 and w['fine']>=.95 and w['coarse']>=.95
            row=dict(dataset=d,view=v,query=p,reference=u,intensity=w['fine'],residual=z)
            vals.append(z)
            if z>=.80:flags.append(row);crossing[d].add(p)
        y=np.array(vals)
        item=dict(dataset=d,view=v,pairs=r['pairs'],coarse=r['coarse_flagged'],flagged=len(y),unique_queries=len(q),
            unique_references=len(t),median=float(np.median(y)) if len(y) else None,
            p95=float(np.quantile(y,.95)) if len(y) else None,maximum=float(y.max()) if len(y) else None,
            residual_ge_80=int((y>=.80).sum()),zero_variance=zeros)
        stats.append(item)
        if len(y):
            for k,j in [('灰度',int(np.argmax([w['fine'] for w in highs]))),('细节',int(y.argmax()))]:
                h=highs[j]
                samples.append(dict(dataset=d,view=v,by=k,query=h['query'],reference=h['reference'],intensity=h['fine'],residual=vals[j]))
        print(d,v,len(y),item['residual_ge_80'],item['maximum'],flush=True)
    n=sum(s['pairs'] for s in stats[:-1]);assert n==6666*3510*5
    z=sum(s['flagged'] for s in stats[:-1])
    counts=dict(across=n,high=z,unique=len(names['neu']|names['gc10']),both=len(crossing['neu']|crossing['gc10']),
                high_residual=sum(t['residual_ge_80'] for t in stats[:-1]),within=stats[-1])
    data=dict(summary=counts,control=controls,tables=stats,extremes=samples,followup=flags,
            files={t.relative_to(ROOT).as_posix():sha(t) for t in (Q/'overlap.json',PROT,Path(__file__),Path(S.__file__))})
    table(Q/'overlap_by_view.csv',stats);table(Q/'overlap_examples.csv',samples)
    if flags:table(Q/'overlap_high_texture.csv',flags)
    write(Q/'texture.json',data)
    count=counts['unique'];z2=counts['high_residual'];high=counts['both'];within=stats[-1]
    lines=['# 跨库同图与纹理审计','',
        '[样本核对](provenance.json) · [初筛](重复样本筛查说明.md) · [补充约定](高相关图对复核约定.md) · [分视图结果](overlap_by_view.csv) · [本机极值图对](高相关图对.html) · [计算收据](texture.json)','',
        '在外部 6,666 张正图与本地 3,510 张开发图之间，未发现文件字节相同或完整解码灰度图完全相同的图像。外部 6,666 张灰度图互异。','',
        f'将每张外部图的整图和四个实际裁窗分别与本地整图比较，共 {n:,} 对。两种分辨率的强度相关都达到 0.95 的有 {z:,} 对，涉及 {count:,} 张外部图。继续比较去除平滑背景后的内部细节，相关达到 0.80 的有 {z2:,} 对，涉及 {high:,} 张外部图。此项为事后诊断。','',
        '|本地库|外部视图起点|两档均高相关|细节相关中位数|细节相关最高|细节相关 ≥0.80|','|---|---:|---:|---:|---:|---:|']
    f=lambda j:'—' if j is None else f'{j:.4f}'
    for t in stats:
        d=t['dataset'];v=t['view']
        lines.append('|'+ '|'.join(map(str,['外部内部互比' if d=='within' else d.upper(),'整图' if v=='full' else v,t['flagged'],f(t['median']),f(t['maximum']),t['residual_ge_80']]))+'|')
    lines+=['',f"外部整图共 {within['pairs']:,} 个不重复图对。相似强度可以来自共用画幅结构和相近照明。纹理指标只能识别部分位置对齐的相似性。165 组同一描述的亮度线性变换核验中，细节相关最低 {controls['minimum']:.8f}。这是函数检查，不能推导实际查重准确率。",'',
            '按既定规则保留全部图像。无法据此排除局部复制、不同裁切、翻转、同卷材相邻帧或生产来源的关联。区间按图像而非卷材重采样，应结合这一局限解读。','']
    emit(Q/'跨库重复检查.md','\n'.join(lines).encode())
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>高相关图对</title><style>body{max-width:1130px;margin:auto;padding:2em;font:16px/1.65 "Microsoft YaHei",sans-serif;color:#17374c;background:#f2f5f5}article{background:white;margin:22px 0;border:1px solid #dbe6e6;padding:16px}div{display:grid;grid-template-columns:1fr 1fr;align-items:center;gap:12px}figure{margin:0;text-align:center;min-width:0}figcaption{overflow-wrap:anywhere;color:#234557;font:13px/1.6 monospace}img,svg{display:block;width:100%;height:auto;max-height:320px;object-fit:contain}h2{font-size:18px;margin:0 0 10px}p{margin:4px 0}a{color:#116c6e}</style><h1>灰度相近的图，纹理也相同吗？</h1>',
       f'<p>在 {n:,} 对跨库组合中，{z:,} 对通过两档灰度筛查，{z2:,} 对同时达到细节相关 0.80。外部内部互比另列。</p>',
       '<p>左侧为外部图或实际窗口，右侧为本地原图或另一张外部图。点击原图可查看完整分辨率。每种视图按强度和细节各取最高的一对，两者可能重合。该页依赖本地数据目录。</p>']
    for t in samples:
        name=t['dataset'].upper() if t['dataset']!='within' else '外部图之间'
        top='整图' if t['view']=='full' else '窗口起点 '+t['view']
        body+=[f"<article><h2>{name} · {top} · {t['by']}最高</h2><p>强度相关 {t['intensity']:.5f}　细节相关 {t['residual']:.5f}</p><div>",
            thumb(t['query'],t['view']),thumb(t['reference'],'full'),'</div></article>']
    emit(Q/'高相关图对.html',('\n'.join(body)+'</html>').encode())
if __name__=='__main__':main()

