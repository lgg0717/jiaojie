"""Traceable fixed-threshold gallery. Original local files are linked, never repackaged."""
from scripts.steel_v3.paper_evidence import *
import gzip,os,json,hashlib
def canvas(ds,box):
    offset=16 if ds=='neu' else 19
    height=640 if ds=='neu' else 313
    return [round(100*(u-v)/d,5) for u,v,d in zip(box,[16,offset]*2,[640,height]*2,strict=True)]
def record(ds,arm,seed,files):
    if arm=='r0':path=ROOT/f'runs/{ds}_r0_s{seed}/validation/predictions.json.gz'
    elif arm=='student':
        p1=f'contour_source/xr_neu_flat_s{seed}' if ds=='neu' else f'contour_compare_source/flat_gc10_recovery_s{seed}'
        path=ROOT/f'runs/{p1}/best/predictions.json.gz'
    else:path=D/ds/f'best/s{seed}/full.json.gz'
    ck(path,files[relative(path)])
    with gzip.open(path,'rt',encoding='utf8') as f:z=json.load(f)
    assert z['seed']==seed and z['dataset']==ds
    return {t['name']:t for t in z['frames']},z['names']
def build(ds):
    data=doc(D/ds/'per_object.json')
    base=doc(G/ds/'best.json')
    frames={};items=[];records=[]
    for arm in ('r0','student','full'):
        for s in SEEDS:
            frames[arm,s],names=record(ds,arm,s,base['files'])
    for id_,v in sorted(data['full']['42'].items()):
        name=v['image'];i=v['idx']
        path=ROOT/'data'/ds/'images'/('val' if ds=='neu' else 'valid')/name
        assert path.is_file() and path.parent.name in ('val','valid')
        ck(path)
        el=dict(ds=ds,id=id_,url='../../../'+relative(path),name=v['class_name'],dominant=v['dominant'],source=v['source'],
                unseen=v['unseen'],ar=round(max(v['original_size'])/min(v['original_size']),3),truth=canvas(ds,v['truth']),models={})
        for arm in ('r0','student','full'):
            el['models'][LABEL[arm]]={}
            for s in SEEDS:
                u=data[arm][str(s)][id_];t=frames[arm,s][name]
                assert (u['idx'],u['class_name'])==(i,names[int(t['targets'][i][0])])
                close(t['truth'][i],v['truth'])
                keep=[j for j,conf in enumerate(t['scores']) if conf>=.25 and t['classes'][j]==t['targets'][i][0]]
                best=max(keep,key=lambda j:t['ious'][i][j],default=None)
                bestiou=0 if best is None else t['ious'][i][best]
                close(bestiou,u['highest_same_class_iou'])
                view={}
                for thr in ('50','75'):
                    j=u['chosen_'+thr];hit=j is not None
                    assert hit==u['hit_'+thr]
                    if hit:assert j in keep and t['ious'][i][j]>=int(thr)/100
                    else:j=best if bestiou>0 else None
                    view[thr]=dict(hit=hit,box=canvas(ds,t['boxes'][j]) if j is not None else None,
                           iou=round(t['ious'][i][j],5) if j is not None else 0,conf=round(t['scores'][j],5) if j is not None else None)
                el['models'][LABEL[arm]][s]=view
                records.append(dict(dataset=ds,object_id=id_,source=u['source'],unseen=u['unseen'],label=u['class_name'],
                     dominant=u['dominant'],aspect=el['ar'],arm=LABEL[arm],seed=s,hit_50=int(u['hit_50']),hit_75=int(u['hit_75']),
                     best_iou_025=bestiou,best_iou_stored=u['max_stored_iou']))
        items.append(el)
    assert len(items)==(64 if ds=='neu' else 66)
    return items,records
def summary(cases):
    rows=[]
    for ds in DATA:
        for part in ('all','residual','dominant','unseen_residual'):
            if part.startswith('unseen') and ds=='neu':continue
            seq=[el for el in cases if el['ds']==ds and (part=='all' or (part=='dominant')==el['dominant'])
                 and (part!='unseen_residual' or el['unseen'])]
            for t in ('50','75'):
                counts={a:np.array([[int(i['models'][a][s][t]['hit']) for s in SEEDS] for i in seq]) for a in ('R0','S','D3')}
                for arm in ('R0','S','D3'):
                    c=counts[arm]
                    delta=(counts['D3']-c).sum(1)
                    rows.append(dict(dataset=ds,group=part,iou=t,arm=arm,truth=len(seq),
                       images=len({el['url'] for el in seq}),sources=len({el['source'] for el in seq}),
                       hit42=int(c[:,0].sum()),hit43=int(c[:,1].sum()),hit44=int(c[:,2].sum()),
                       recall_pct=float(c.mean()*100),never=int((c.sum(1)==0).sum()),always=int((c.sum(1)==3).sum()),
                       d3_more_hits=int((delta>0).sum()),d3_fewer_hits=int((delta<0).sum()),tied=int((delta==0).sum())))
    return rows
def html(items):
    template=Path(__file__).with_name('cases_template.html');ck(template)
    return template.read_text('utf8').replace('/*RAW*/[]',json.dumps(items,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
if __name__=='__main__':
    ck(Path(__file__));ck(Path(__file__).with_name('paper_evidence.py'))
    work=[build(d) for d in DATA]
    items=sum([v[0] for v in work],[]);records=sum([v[1] for v in work],[])
    assert len(records)==1170
    page=html(items)
    stats=summary(items)
    table(Q/'dev_objects.csv',records);table(Q/'dev_object_counts.csv',stats)
    emit(Q/'细长逐框.html',page.encode('utf8'))
    write(Q/'case_audit.json',dict(files=CACHE,frames=len({el['url'] for el in items}),objects=len(items),rows=len(records),html=sha(Q/'细长逐框.html')))
    print(len(items),len(records),len(page))

