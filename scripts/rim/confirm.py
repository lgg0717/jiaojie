"""Second implementation of line contrast, output projectors and held-source coverage."""
import argparse,io,csv
from scripts.rim.extract import (DATA,SEEDS,LOCK,WORK,OUT,ROOT,read,digest,serial,put,environment,inputs,
                                 model,readback,checked,read_images,torch,np,deepcopy,profile_model)
from models.rim.contrast import RANK,TYPES,ALL,Accumulate,segments,expand,split,basis
from scripts.continuity.parts import support


def check_segments():
    rng=np.random.default_rng(890)
    worst=0.
    for m in (20,40):
        for u in range(8):
            boxes=rng.uniform(0,640,(2,9,4))
            boxes[0,0]=[0,0,640,2]
            boxes[0,1]=[636,0,640,640]
            lo=np.minimum(boxes[:,:,:2],boxes[:,:,2:])
            hi=np.maximum(boxes[:,:,:2],boxes[:,:,2:])
            t=torch.tensor(np.concatenate([np.zeros((2,9,1)),(lo+hi)/2,hi-lo],-1))
            keep=t[...,3:].min(-1).values>0
            ix,idx,w=segments(t,keep,m)
            np.testing.assert_allclose(w.numpy().sum(-1),0,atol=1.e-11)
            A=rng.normal(size=(len(t),m,m))
            fast=(w.flatten(1,2)@torch.tensor(A[ix.numpy()].reshape(len(ix),-1,1))).reshape(-1,2,2).numpy()
            slow=np.zeros_like(fast)
            for k,(a,b) in enumerate(zip(ix.tolist(),idx.tolist())):
                L,H=lo[a,b]*m/640,hi[a,b]*m/640
                for j,d in enumerate(np.argsort(H-L)):
                    z=A[a].T if d==0 else A[a]
                    h=1-d
                    for r in range(m):
                        wt=max(0,min(H[h],r+1.)-max(L[h],float(r)))/(H[h]-L[h])
                        if not wt:continue
                        for y,(bound,offset) in enumerate(((L[d],1),(H[d],-1))):
                            q=np.arange(m)+.5
                            inside=np.interp(bound+.5*offset,q,z[:,r])
                            outside=np.interp(bound-.5*offset,q,z[:,r])
                            slow[k,j,y]+=(inside-outside)*wt
            worst=max(worst,float(abs(slow-fast).max()))
    assert worst<1.e-10,worst
    return worst


@torch.no_grad()
def unit():
    print('independent mask error',check_segments(),flush=True)
    import torch.nn.functional as F
    from scripts.subspace.sample import sample_set
    for ds in DATA:
        ref,base,names,meta=model(ds,42)
        _,piece=sample_set(ds)
        ids,truth,ptr,cells=readback(ds,piece)
        assert len(cells)==ptr[-1]
        acc=Accumulate(ref,base,names)
        x,tg,thin=next(read_images(ds,piece,2))
        given={}
        def listen(k):
            def hook(_,x):given[k]=x[0].clone()
            return hook
        hooks=[ref.get_submodule(k).conv.register_forward_pre_hook(listen(k)) for k in names]
        acc.labels(tg,thin,False)
        ref(x)
        for h in hooks:h.remove()
        acc.close()
        saved={}
        add=0
        for k in names:
            R,sd=acc.weights[k]
            orig=ref.get_submodule(k)
            pair=base.get_submodule(k)
            xx=given[k]
            expected=(orig.conv(xx)-pair[1].conv(pair[0](xx)))/sd[None,:,None,None]
            approx=F.conv2d(xx.double(),R,stride=orig.conv.stride,padding=1)
            torch.testing.assert_close(approx,expected,rtol=.001,atol=.002)
            u=basis(acc.cov[k][2])
            A,B=split(R,sd,u)
            saved[k]=(A,B)
            add+=len(sd)*acc.sizes[k]**2
        n=expand(deepcopy(base),saved).eval()
        for k,(A,B) in saved.items():
            xx=given[k]
            q=base.get_submodule(k)
            y=q[1].conv(q[0](xx))+F.conv2d(F.conv2d(xx,A.float(),stride=q[0].stride,padding=1),B.float()[:,:,None,None])
            current=n.get_submodule(k)
            torch.testing.assert_close(q[1].act(q[1].bn(y)),current(xx),rtol=.0001,atol=.0001)
        diff=(n(x)[0]-n.fuse(verbose=False)(x)[0]).abs().max()
        assert diff<.12
        tmp=expand(deepcopy(base),saved).eval()
        p,g=profile_model(tmp)
        print(ds,len(ids),p-meta['parameters'],g-meta['ops']+add,float(diff),flush=True)
        assert p-meta['parameters']==25600 and g-meta['ops']+add==45619200
        del n,ref,base,tmp


def entries(ds,s):
    d=WORK/f'{ds}_{s}'
    meta=read(d/'summary.json')
    assert meta['lock']==digest(LOCK) and meta['dataset']==ds and meta['seed']==s
    assert all(digest(d/k)==v for k,v in meta['files'].items())
    layers=[];each=[]
    with np.load(d/'factors.npz') as f:
        assert f['true_counts'].tolist()==meta['observations']
        for i,k in enumerate(f['keys']):
            lines=f[f'lines{i}']
            normal=lines[:,0].reshape(-1,lines.shape[-1])
            along=lines[:,1].reshape(-1,lines.shape[-1])
            E=f[f'error{i}'].reshape(lines.shape[-1],-1)
            sd=f[f'sd{i}']
            assert min(np.sum(normal**2),np.sum(along**2))>0
            for j,m in enumerate(TYPES):
                v,U=np.linalg.eigh(f[f'M{i}'][j])
                assert v[-RANK]-v[-RANK-1]>1.e-13*v[-1]
                X=U[:,-RANK:]
                L=X@X.T
                A=f[f'a_{m}_{i}'].reshape(RANK,-1);B=f[f'b_{m}_{i}']
                np.testing.assert_allclose((B@A)/sd[:,None],L@E,rtol=1.e-7,atol=1.e-9)
                row=dict(dataset=ds,seed=s,layer=str(k),arm=m)
                for tag,vals in [('normal',normal),('along',along)]:
                    err=vals-vals@L
                    ratio=1.-(err**2).sum()/(vals**2).sum()
                    np.testing.assert_allclose(ratio,((vals@X)**2).sum()/(vals**2).sum(),atol=1.e-10)
                    row[tag]=float(ratio)
                layers.append(row)
    ids,truth,ptr,cells=readback(ds,checked(ds)[1])
    with np.load(d/'locations.npz') as f:
        pred=f['prediction'].astype(float)
    assert pred.shape==(len(ALL),len(cells),5) and np.isfinite(pred).all()
    assert pred[:,:,4].min()>=0 and pred[:,:,4].max()<=1
    for i,r in enumerate(ids):
        row=dict(dataset=ds,seed=s,image=r[1],index=int(r[2]),source=r[3],name=r[4],thin=int(r[5]))
        for j,m in enumerate(ALL):
            xx=pred[j,ptr[i]:ptr[i+1]]
            curve,ov=support(truth[i],xx[:,:4],xx[:,4])
            own=[max(xx[ov>=t/100,4],default=0.) for t in range(50,100,5)]
            np.testing.assert_array_equal(curve,own)
            row[m]=float(curve.mean())
        each.append(row)
    return layers,each


def average(rows,key):
    return sum(r[key]for r in rows)/len(rows)


def report(limit,action):
    assert read(LOCK)['files']==inputs()
    seeds=(42,) if limit=='42' else SEEDS
    layers=[];cases=[];items=[];brief=[]
    hashes={}
    for ds in DATA:
        for s in seeds:
            l,e=entries(ds,s);layers.extend(l);cases.extend(e)
            hashes[f'{ds}_{s}']=digest(WORK/f'{ds}_{s}/summary.json')
            for m in ALL:
                row=dict(dataset=ds,seed=s,arm=m)
                lab=[x for x in l if x['arm']==m]
                row['captured']=average(lab,'normal')if lab else 0.
                for g,sel in [('thin',lambda r:r['thin']),('all',lambda r:True),('others',lambda r:not r['thin'])]:
                    row[g]=average([r for r in e if sel(r)],m)
                items.append(row)
        for m in ALL:
            keep=[i for i in items if i['dataset']==ds and i['arm']==m]
            brief.append(dict(dataset=ds,arm=m,**{k:average(keep,k)for k in ('captured','thin','all','others')}))
    def group(ds,m,k):return next(r[k] for r in brief if r['dataset']==ds and r['arm']==m)
    flag={ds:dict(energy=all(group(ds,'rim','captured')>group(ds,m,'captured')for m in ('ends','raw')),
                  thin=group(ds,'rim','thin')>group(ds,'off','thin')) for ds in DATA}
    groupgain=sum(group(ds,'rim','all')-group(ds,'off','all')for ds in DATA)/2
    good=all(all(v.values()) for v in flag.values())and groupgain>=0
    out=dict(lock=digest(LOCK),files=hashes,statistics=brief,decision=flag,global_gain=groupgain,proceed=good)
    doc=['# 保留长边对比的融合残差投影','',
         '[训练图预设](训练图预设.md) · [计算程序](../../scripts/rim/extract.py) · [独立复核](../../scripts/rim/confirm.py)','',
         '种子为 '+ '、'.join(map(str,seeds))+'。数字采用百分制。每库固定 64 张训练图，不参与这层校准。回收率是沿标注长边积分的两侧残差差值平方能量被恢复的比例，先逐层再等权平均。其余为同一标注内格点的十档候选支持度。未扣除误报，母模型已经训练过这些图像。','',
         '| 库 | 方案 | 长边差分回收率 | 细长支持度 | 其余支持度 | 全部支持度 |','|---|---|---:|---:|---:|---:|']
    for r in brief:
        name={'off':'原压缩','rim':'长边内外','ends':'短边内外','raw':'全图等权'}[r['arm']]
        doc.append('| '+r['dataset']+' | '+name+' | '+' | '.join(f"{100*r[k]:.4f}"for k in ('captured','thin','others','all'))+' |')
    doc+=['',('达到预设的下一步检查条件。'if good else '没有达到预设。有利与不利结果均保留，不继续这一方法。'),
          '这里不评价验证集 AP、模型最终精度或端到端速度。']
    def render(rows):
        st=io.StringIO()
        w=csv.DictWriter(st,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
        return st.getvalue().encode('utf8')
    for k,data in [('readout'+limit+'.json',serial(out)),('复核结果'+limit+'.md',('\n'.join(doc)+'\n').encode()),
                   ('layers'+limit+'.csv',render(layers)),('objects'+limit+'.csv',render(cases)),('summary'+limit+'.csv',render(items))]:
        if action=='write':put(OUT/k,data)
        if action!='preview':assert (OUT/k).read_bytes()==data
    print(flag,round(100*groupgain,4),good,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('limit',choices=('42','all'))
    parser.add_argument('action',choices=('preview','write','verify'))
    opt=parser.parse_args()
    environment()
    report(opt.limit,opt.action)
