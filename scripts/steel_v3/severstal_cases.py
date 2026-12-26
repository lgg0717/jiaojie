"""Linked original-image viewer, all-first matches. No training or extra model predictions."""
from scripts.steel_v3 import severstal_replay as R, severstal_masks as M
from scripts.steel_v3.severstal_summary import (Q,ROOT,SEEDS,ARMS,NAME,cache,read,sha,table,write,emit,relative)
from pathlib import Path
import json, numpy as np, csv, re, sys,gc
BASE=Path(__file__).with_name('severstal_view.html')
GROUPS=('all','thin','wide','tall','other','class3','no3')
def make():
    subset=read(M.BOX)
    assert sha(M.BOX)==read(Q/'masks.json')['rle_boxes']
    paths=[BASE,Path(__file__),M.BOX,Q/'外部逐框口径.md',Q/'summary.json',Q/'external_strata.csv',Path(R.__file__),R.P/'manifest.json']
    manifest=read(R.P/'manifest.json')['files']
    book=[];index=[];groups=[];offsets=[0];labels=[]
    for j,r in enumerate(manifest):
        n=r['name']
        assert re.fullmatch('[a-zA-Z0-9_]+[.]jpg',n) and (R.P/'images'/n).is_file()
        gt=subset[n]
        for k,(c,x,y,z,w) in enumerate(gt):
            wide=z-x>=4*(w-y);tall=w-y>=4*(z-x);thin=wide or tall
            groups.append((True,thin,wide,tall,not thin,thin and c==3,thin and c!=3))
            index.append(dict(name=n,object=k+1,source_class=c,x1=x,y1=y,x2=z,y2=w,
                          shape='wide' if wide else 'tall' if tall else 'other'))
        labels.append(np.asarray(gt,np.float32))
        book.append([n,gt,[]]);offsets.append(offsets[-1]+len(gt))
    groups=np.asarray(groups,bool)
    assert len(book)==6666 and len(index)==19958 and groups[:,1].sum()==8141
    hits=np.zeros((3,3,2,len(index)),bool)
    with open(Q/'external_strata.csv',encoding='utf-8-sig',newline='') as f:frame=list(csv.DictReader(f))
    figures=[]
    for i,a in enumerate(ARMS):
        for l,s in enumerate(SEEDS):
            archived=Q/'models'/f'rle_{a}_s{s}.json';prev=read(archived)
            assert prev['sha256']==sha(cache(a,s))
            paths.extend([archived,cache(a,s)])
            det=0
            for j,(row,gt,f) in enumerate(zip(book,labels,R.load(cache(a,s))['frames'],strict=True)):
                assert f['name']==row[0]
                orig=np.asarray(f['pred'],np.float32).reshape(-1,6)
                p=orig[orig[:,4]>=.25]
                z=R.overlap(gt[:,1:],p)
                matched=R.match(dict(scores=p[:,4],classes=np.zeros(len(p)),targets=np.zeros((len(gt),5)),ious=z),
                      np.ones(len(gt),bool),[.5,.75])
                for b,ix in enumerate(matched.T):
                    selected=ix[ix>=0]
                    assert len(np.unique(selected))==len(selected)
                    hits[i,l,b,offsets[j]+selected]=True
                encoded=np.column_stack([np.rint(p[:,:4].astype(float)*1000),np.rint(p[:,4].astype(float)*1.e6),matched]).astype(int)
                row[2].append(encoded.tolist());det+=len(p)
            assert len(book[0][2])==i*3+l+1 and det==prev['operating']['detections']
            assert hits[i,l,0].sum()==prev['operating']['all_hits']
            assert hits[i,l,0,groups[:,1]].sum()==prev['operating']['thin_hits_full_match']
            for b,thr in enumerate((.5,.75)):
                for g,group in enumerate(GROUPS):
                    ch=[r for r in frame if r['method']==NAME[a] and r['seed']==str(s) and float(r['iou'])==thr and r['rule']=='fixed' and r['group']==group]
                    assert len(ch)==1,(a,s,b,group)
                    mask=groups[:,g];actual=int(hits[i,l,b,mask].sum())
                    assert actual==int(float(ch[0]['hits'])) and int(mask.sum())==int(float(ch[0]['n']))
                for row,ok in zip(index,hits[i,l,b],strict=True):row[f'{NAME[a]}_{s}_{int(100*thr)}']=int(ok)
            figures.append(int(det))
            print(NAME[a],s,det,flush=True)
    trans=[];stability=[]
    for b,thr in enumerate((50,75)):
        for g,group in enumerate(GROUPS):
            m=groups[:,g];n=int(m.sum())
            for i,a in enumerate(ARMS):
                des=hits[i,:,b][:,m]
                h=np.bincount(des.sum(0),minlength=4)
                assert h.sum()==n
                stability.append(dict(iou=thr,group=group,method=NAME[a],n=n,never=int(h[0]),once=int(h[1]),twice=int(h[2]),always=int(h[3])))
                if a=='gain':continue
                for l,s in enumerate(SEEDS):
                    ref=des[l];full=hits[2,l,b,m]
                    bins=np.bincount(ref.astype(int)+2*full,minlength=4)
                    assert bins.sum()==n and bins[2]-bins[1]==int(full.sum()-ref.sum())
                    trans.append(dict(iou=thr,group=group,reference=NAME[a],seed=s,n=n,
                        miss_both=int(bins[0]),lost=int(bins[1]),gained=int(bins[2]),hit_both=int(bins[3]),
                        net_hits=int(bins[2]-bins[1])))
    assert sum(1 for row in book if len(row[2])==9)==6666
    payload=json.dumps(book,ensure_ascii=True,separators=(',',':'))
    assert '<' not in payload and BASE.read_text(encoding='utf8').count('ROW_DATA_MARKER')==1
    h=BASE.read_text(encoding='utf8').replace('ROW_DATA_MARKER',payload)
    table(Q/'external_objects.csv',index);table(Q/'external_transitions.csv',trans)
    table(Q/'external_stability.csv',stability);emit(Q/'外部逐框.html',h.encode())
    paths.extend(Q/n for n in ('external_objects.csv','external_transitions.csv','external_stability.csv','外部逐框.html'))
    write(Q/'external_gallery.json',dict(data='rle',objects=len(index),images=len(book),figures=figures,
          rows_compared=2*9*len(GROUPS),files={relative(p):sha(p) for p in paths}))
    lines=['# 同一外部目标在工作点上的变化','',
          '[本机查看全部框](外部逐框.html) · [逐框结果](external_objects.csv) · [命中变化](external_transitions.csv) · [三次重复性](external_stability.csv) · [分析约定](外部逐框口径.md)','',
          '按原掩膜 8 连通标注，在正图上以置信度 0.25 先匹配全体，再取 8,141 个细长目标。新增与失去均以同编号的 D3 相对该对照为准。计数单位为标注框，不能把三行相加作为样本量。','',
          '|IoU|对照|编号|均未命中|失去|新增|均命中|净增|','|---|---|---|---:|---:|---:|---:|---:|']
    for x in trans:
        if x['group']=='thin':lines.append('|'+'|'.join(str(x[k]) for k in ('iou','reference','seed','miss_both','lost','gained','hit_both','net_hits'))+'|')
    lines+=['','|IoU|方法|三次均漏|命中一次|命中两次|三次均中|','|---|---|---:|---:|---:|---:|']
    for x in stability:
        if x['group']=='thin':lines.append('|'+'|'.join(str(x[k]) for k in ('iou','method','never','once','twice','always'))+'|')
    lines+=['','IoU 栏以百分数表示。按工作点描述的单个目标变化与 AP 差值是不同统计量。先匹配全体与单独匹配细长组的结果可能不同。仅看新增会遗漏被替换的命中与额外误报。']
    emit(Q/'外部命中转移.md',('\n'.join(lines)+'\n').encode())
if __name__=='__main__':make()

