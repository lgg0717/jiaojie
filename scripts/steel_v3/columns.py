"""After high-contrast edge flags, quantify the shared column profile. This does not remove any sample."""
from scripts.steel_v3 import severstal_texture as T
from scripts.steel_v3.severstal_summary import Q,ROOT,read,sha,relative,table,write,emit
from pathlib import Path
import numpy as np
def remove(v):
    profile=v.mean(axis=0,keepdims=True)
    centered=v-profile
    a=centered/np.maximum(np.linalg.norm(centered),1.e-10)
    fraction=np.sum(profile**2)*len(v)/max(1.e-10,(v**2).sum())
    return a,float(fraction)
def main():
    source=Q/'texture.json'
    doc=read(source)
    rows=[];checks=[]
    for item in doc['followup']:
        if item['dataset']=='within':continue
        v=None if item['view']=='full' else int(item['view'])
        a,b=T.fine(item['query'],v),T.fine(item['reference'],None)
        assert abs(float(a@b)-item['residual'])<1.e-6
        la,xa=remove(a.reshape(56,120));lb,xb=remove(b.reshape(56,120))
        va,vb=T.desc(item['query'],v),T.desc(item['reference'],None)
        rmse=np.sqrt(np.square(va.astype(float)-vb.astype(float)).mean())
        corr=float((la*lb).sum())
        rows.append(dict(**item,rms128=float(rmse),left_column_energy=xa,right_column_energy=xb,after_columns=corr))
    assert len(rows)==doc['summary']['high_residual']
    rows.sort(key=lambda x:-x['after_columns'])
    counts={k:int(sum(q['dataset']==k for q in rows)) for k in ('neu','gc10')}
    summ=dict(counts=counts,min_rmse=min(r['rms128'] for r in rows),max_correlation=rows[0]['after_columns'],
       min_fraction=min(min(q['left_column_energy'],q['right_column_energy']) for q in rows),
       median_fraction=float(np.median([q[k+'_column_energy'] for q in rows for k in ('left','right')])))
    table(Q/'profile_pairs.csv',rows)
    write(Q/'profile_check.json',dict(summary=summ,files={relative(p):sha(p) for p in
        (source,Path(__file__),Path(T.__file__),Q/'profile_pairs.csv')}))
    md=['# 高相关跨库图对的列背景检验','',
      '在[原始筛查](跨库重复检查.md)后，查看 384 窗口下细节相关最高的一对，可以观察到两张图都在画幅左侧约四分之一处从钢材表面进入暗背景。直边位置一致也会带来较高的纹理相关。基于此观察，对上轮所有达到 0.80 的跨库图对增加列背景检查。这是事后描述，未据此排除图像或重新定义重复。','',
      f"达到该条件的 {len(rows)} 对中，NEU 涉及 {counts['neu']} 对，GC10 涉及 {counts['gc10']} 对。取两图的 128 × 64 灰度描述，直接逐点计算均方根差，最小为 {summ['min_rmse']:.3f} 个灰度级。对上轮的 56 × 120 内区残差，再逐列减去该列的平均值。列均值剖面占残差总能量的中位数为 {100*summ['median_fraction']:.1f}%，最小值为 {100*summ['min_fraction']:.1f}%。去列均值后，归一化相关的最高值为 {summ['max_correlation']:.4f}。",'',
      '该步骤会同时去除部分纵向真实纹理，不能据此证明图像来自不同卷材。这里的缩放灰度差也不能与外部全图原分辨率的近重复规则直接类比。保留所有原始高相关记录。','',
      '[逐对记录](profile_pairs.csv) · [本机原图](跨库列背景.html) · [摘要核对](profile_check.json)','']
    emit(Q/'列背景复核.md','\n'.join(md).encode())
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>跨库列背景检查</title><style>body{font:16px/1.6 "Microsoft YaHei",sans-serif;max-width:1170px;margin:auto;padding:22px;color:#163849}article{margin-bottom:34px;border-top:2px solid #92bec1}div{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center}figure{margin:0}svg,img{display:block;max-height:260px;width:100%;object-fit:contain}figcaption{font:14px/1.6 monospace;color:#364458}h2{font-size:18px}</style><h1>相似亮暗边界的跨库图对</h1><p>左为外部图或相应窗口，右为开发图。按去除列背景后的细节相关降序。点击图片查看完整原图。所有图像均保留在评估中。</p>']
    for i,r in enumerate(rows):
        html.extend([f"<article><h2>{i+1} · {r['dataset'].upper()} · 视图 {r['view']} · 细节相关 {r['residual']:.4f} · 去列均值后 {r['after_columns']:.4f}</h2><div>",
                     T.thumb(r['query'],r['view']),T.thumb(r['reference'],'full'),'</div></article>'])
    emit(Q/'跨库列背景.html',('\n'.join(html)+'</html>').encode())
    print(summ)
if __name__=='__main__':main()

