"""Read-only attribution from archived development detections, no evaluation of new candidates."""
from collections import Counter,defaultdict
import csv,gzip,hashlib,json
from pathlib import Path
from statistics import mean
import numpy as np
from scripts import metrics as M
from models.steel_v2 import priority as P
from scripts.u1_review.literature import ROOT,OUT,write,writecsv

REPORT=ROOT/'reports/steel_unified'
RUN=ROOT/'runs/steel_unified'
WINDOW={'neu':(16,16,656,656),'gc10':(16,19,656,332)}
SEEDS=(42,43,44)
OWN=('position','neutral','rank','unified')
ADD=('priority','geometry','teacher_u')
BASE=('r0','student')
DECLARED=('all','slender','slender_without_dominant','other')
ORDER=('r0','student','position','neutral','unified')
HASHES={}
def note(p,digest=None):
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if digest is not None:assert h==digest,p
    HASHES[p.relative_to(ROOT).as_posix()]=h
def meta(p):
    note(p)
    return json.loads(p.read_bytes())
def get(d,role,k,s,files):
    if k in OWN+ADD:
        p=RUN/d/('explain' if k in ADD else role)/('s%d'%s)/(k+'.json.gz')
    elif k=='student':
        root=('contour_source/xr_neu_flat_s' if d=='neu' else 'contour_compare_source/flat_gc10_recovery_s')+str(s)
        p=ROOT/'runs'/root/role/'predictions.json.gz'
    else:
        assert k=='r0'
        p=ROOT/'runs'/f'{d}_r0_s{s}'/('validation' if role=='best' else 'last_validation')/'predictions.json.gz'
    note(p,files[p.relative_to(ROOT).as_posix()])
    with gzip.open(p,'rt',encoding='utf-8') as src:
        r=json.load(src)
    assert r['dataset']==d and r['seed']==s and len(r['frames'])=={'neu':144,'gc10':230}[d]
    assert r['names'][-1]==M.DOMINANT[d]
    return r
def same(a,b):
    assert a['names']==b['names'] and a['iou_thresholds']==b['iou_thresholds']
    for f,g in zip(a['frames'],b['frames'],strict=True):
        assert all(f[k]==g[k] for k in ('name','source','size','targets','truth','shape'))
def arr(f):
    return np.column_stack((np.array(f['boxes']).reshape(-1,4),f['scores'],f['classes'])).astype(np.float32)
def key(b):
    return Counter(map(tuple,b[:,[0,1,2,3,5]].tolist()))
def audit(ds,runs,s,role):
    items=Counter()
    tags=[]
    for frame in range(len(runs['unified']['frames'])):
        b={k:arr(v['frames'][frame]) for k,v in runs.items()}
        x=b['student'];z=b['position'];q=b['neutral'];u=b['unified']
        w=WINDOW[ds]
        assert np.array_equal(x[:,4:],z[:,4:])
        assert key(z)==key(q)==key(u)
        assert np.array_equal(P.process(q,w,4),u)
        clip=x.copy();clip[:,:4]=P.clip(x[:,:4],w)
        assert key(b['rank'])==key(clip)
        if 'priority' in b:assert np.array_equal(P.process(x,w,4),b['priority'])
        items.update(dict(frames=1,boxes=len(u),coincident_scores=len(x)-len(set(x[:,4])),
                         moved_after_clipping=int(np.any(clip[:,:4]!=z[:,:4],axis=1).sum()),
                         clipped=int(np.any(x[:,:4]!=clip[:,:4],axis=1).sum()),
                         neutral_025=int((q[:,4]>=.25).sum()),u1_025=int((u[:,4]>=.25).sum()),
                         changed_order_frames=int(not np.array_equal(q[:,[0,1,2,3,5]],u[:,[0,1,2,3,5]]))))
        f=runs['student']['frames'][frame]
        n=len(f['targets'])
        slender=M.groups(f)['slender']
        hits=M.match(f,np.ones(n,bool),[.30])[:,0]
        initial={k:j for j,k in enumerate(hits) if k>=0 and f['scores'][j]>=.25}
        for i,t in enumerate(f['targets']):
            c=int(t[0]);gt=np.array(f['truth'][i])
            group='other' if not slender[i] else ('dominant' if c==len(runs['student']['names'])-1 else 'remaining')
            row=dict(dataset=ds,role=role,seed=s,frame=f["name"],source=f["source"],idx=i,
                     label=runs['student']['names'][c],group=group)
            for name in ('student','priority','geometry','unified','r0'):
                if name not in runs:continue
                y=runs[name]['frames'][frame]
                row['max_'+name]=max([a for a,label in zip(y['ious'][i],y['classes'],strict=True) if label==c],default=0.)
            if i in initial:
                j=initial[i]
                assert np.count_nonzero(x[:,4]==x[j,4])==1 or all(x[l,5]!=c for l in np.flatnonzero(x[:,4]==x[j,4]) if l!=j)
                row['frozen_student_index']=j
                for a,v in (('student',x),('clip',clip),('corrected',z)):
                    p=v[j,:4].astype(float)
                    length=gt[2:]-gt[:2]
                    area=np.prod((np.minimum(gt[2:],p[2:])-np.maximum(gt[:2],p[:2])).clip(0))
                    v_iou=area/(np.prod(length)+np.prod(p[2:]-p[:2])-area)
                    if a!='clip':
                        src=runs['student' if a=='student' else 'position']['frames'][frame]
                        assert abs(src['ious'][i][j]-v_iou)<2e-6
                    err=np.abs((p-gt).reshape(2,2)).mean(0)/length
                    j0=int(np.argmin(t[3:]))
                    row[a+'_short']=float(err[j0]);row[a+'_long']=float(err[1-j0])
                    row[a+'_iou']=float(v_iou)
            tags.append(row)
    return dict(dataset=ds,role=role,seed=s,**items),tags
def per_iou(r):
    sl,ap=M.group_metrics(r,'slender')
    full,all_ap=M.group_metrics(r,'all')
    n=np.array([sl['classes'][k]['n'] for k in r['names']])
    nall=np.array([full['classes'][k]['n'] for k in r['names']])
    sums=np.zeros((3,10),int)
    for f in r['frames']:
        hits=M.match(f,M.groups(f)['all'],r['iou_thresholds'])[np.array(f['scores'])>=.25]
        mask=M.groups(f)['slender']
        cl=np.asarray(f['targets']).reshape(-1,5)[:,0]
        for j,t in enumerate(hits.T):
            keep=t[t>=0]
            sums[:,j]+=[len(keep),mask[keep].sum(),(mask[keep]&(cl[keep]!=len(n)-1)).sum()]
    return dict(all=all_ap[nall>0].mean(0)*100,slender=np.average(ap,0,n)*100,
        slender_without_dominant=np.average(ap[:-1],0,n[:-1])*100,
        macro_present=ap[n>0].mean(0)*100,remaining_macro_present=ap[:-1][n[:-1]>0].mean(0)*100,
        dominant=ap[-1]*100,hits=sums,n=n,nall=nall)
def meanvec(p,key):
    return np.mean([e[key] for e in p],axis=0)
def cond(rows):
    out=[]
    for g in ('slender','remaining','dominant','other'):
        z=[r for r in rows if (g=='slender' and r['group']!='other') or r['group']==g]
        v=[t for t in z if 'frozen_student_index' in t]
        vals=dict(group=g,instances=len(z)//3,opportunities=len(z),fixed=len(v),distinct_fixed=len({(r['frame'],r['idx']) for r in v}))
        for k in z[0]:
            if k.startswith('max_'):
                vals[k]=mean(r[k] for r in z)
                vals[k+'_n50']=sum(r[k]>=.5 for r in z)
                vals[k+'_n75']=sum(r[k]>=.75 for r in z)
        for k in ('iou','short','long'):
            for h in ('student','clip','corrected'):
                vals[h+'_'+k]=mean(r[h+'_'+k] for r in v) if v else ''
            diff=np.asarray([r['corrected_'+k]-r['clip_'+k] for r in v])
            vals['increased_'+k]=int((diff>1e-9).sum())
            vals['decreased_'+k]=int((diff< -1e-9).sum())
            vals['equal_'+k]=int((np.abs(diff)<=1e-9).sum())
        out.append(vals)
    return out
def storecsv(name,rows):
    keys=dict.fromkeys(k for r in rows for k in r)
    writecsv(OUT/(name+'.csv'),[{k:r.get(k,'') for k in keys} for r in rows])
def run():
    note(Path(__file__).resolve());note(Path(M.__file__));note(Path(P.__file__));note(OUT/'归因复核口径.md')
    src=REPORT/'arm_AP.csv';note(src)
    with src.open('r',encoding='utf-8-sig') as f:
        table={(r['dataset'],r['role'],r['arm']):r for r in csv.DictReader(f)}
    identities=[];details=[];iou=[];anchors=[];path=[];contrib=[];contrasts=[]
    for d in WINDOW:
        inputs=meta(ROOT/'reports/steel_v2/study/flat'/d/'lock.json')['files']
        for role in ('best','last'):
            rep=meta(REPORT/d/(role+'.json'))
            assert rep['configuration']=={'ratio':4,'blend':.5}
            files={**inputs,**rep['files']}
            comparisons=dict(rep['comparisons'])
            arms=BASE+OWN
            if role=='best':
                z=meta(REPORT/d/'controls.json')
                files.update(z['files']);arms+=ADD
                comparisons.update({k:v['unified_minus_control'] for k,v in z['outcomes'].items()})
            data=defaultdict(list);rays=[]
            for s in (SEEDS if d!='neu' else (42,43,44,45,46)):
                r={k:get(d,role,k,s,files) for k in (arms if s in SEEDS else ['r0'])}
                for k,t in r.items():
                    same(r['r0'],t)
                    data[k].append(per_iou(t))
                if s in SEEDS:
                    row,v=audit(d,r,s,role)
                    identities.append(row);rays.extend(v)
            anchors.extend(dict(dataset=d,role=role,**v) for v in cond(rays))
            details.extend(rays)
            for a,items in data.items():
                n=items[0]['n'];ns=len(items)
                assert sum(n)==(64 if d=='neu' else 66) and all((t['n']==n).all() for t in items)
                hits=np.sum([t['hits'] for t in items],axis=0)
                b={k:meanvec(items,k) for k in ('all','slender','slender_without_dominant','macro_present','remaining_macro_present','dominant')}
                z=table[d,role,a]
                assert int(z['seeds'])==ns
                for k in ('all','slender','slender_without_dominant'):
                    assert abs(b[k].mean()-float(z[k]))<1e-8,(d,role,a,k,b[k].mean(),float(z[k]))
                for j in range(10):
                    iou.append(dict(dataset=d,role=role,arm=a,seeds=ns,IoU=.5+.05*j,**{k:v[j] for k,v in b.items()},
                          TP_all_025=hits[0,j],TP_slender_025=hits[1,j],TP_remaining_025=hits[2,j],n_remaining=sum(n[:-1])*ns))
                base=data['r0']
                lead=(b['dominant'].mean()-meanvec(base,'dominant').mean())*n[-1]/n.sum()
                delta=b['slender'].mean()-meanvec(base,'slender').mean()
                rest=(b['slender_without_dominant'].mean()-meanvec(base,'slender_without_dominant').mean())*n[:-1].sum()/n.sum()
                assert abs(lead+rest-delta)<1e-9
                contrib.append(dict(dataset=d,role=role,arm=a,n_dom=n[-1],n_total=n.sum(),delta=delta,
                             dominant_pp=lead,remaining_pp=rest,dom_share_pct=lead/delta*100 if abs(delta)>1e-6 else '',
                             **{k:v.mean() for k,v in b.items()}))
            for k in DECLARED:
                for a,b in zip(ORDER,ORDER[1:]):
                    row=lambda h:float(table[d,role,h][k])
                    path.append(dict(dataset=d,role=role,metric=k,start=a,end=b,A=row(a),B=row(b),delta=row(b)-row(a)))
                for a,values in comparisons.items():
                    z=values[k]
                    assert abs(z['value']-row('unified')+row(a))<1e-8
                    contrasts.append(dict(dataset=d,role=role,metric=k,control=a,unified=row('unified'),reference=row(a),
                                     diff=z['value'],lower=z['joint95'][0],upper=z['joint95'][1]))
            print(d,role,len(rays),len(data),'archived arms verified',flush=True)
    for k,v in dict(frame_checks=identities,matched_frames=details,overlap=iou,localization=anchors,
                    path=path,composition=contrib,contrasts=contrasts).items():storecsv(k,v)
    write(OUT/'attribution.json',json.dumps(dict(files=HASHES,readouts=len(contrib),only_archived_predictions=True,
        coordinates_identical='position=neutral=unified, clipped student=rank, for best also equal to priority',
        validation_only=True,exploratory=True),ensure_ascii=False,indent=2,sort_keys=True).encode('utf8'))
if __name__=='__main__':run()
