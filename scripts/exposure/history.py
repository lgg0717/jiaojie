"""Step cadence and geometry signal on previously saved assignments. No network updates."""
import io,math,csv,sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/exposure'
def h(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def output(name,body,verify):
    path=REPORT/name
    if verify:assert path.read_bytes()==body.encode('utf8'),name
    else:
        with path.open('xb') as f:f.write(body.encode('utf8'))
    return path
def timeline(nb,at):
    prev=-1;steps=[]
    for i in range(nb*at):
        n=max(1,int(np.interp(i,[0,2*nb],[1,4]).round()))
        if i-prev>=n:
            steps.append((prev+1,i))
            prev=i
    return steps
def size(m):
    m=np.asarray(m,float)
    return float(m.sum()**2/(m@m))
def inspect(db,at):
    nb=int(db['batches'])
    assert nb==81 and int(db['epoch'])==at
    lo=nb*(at-1)
    steps=timeline(nb,at)
    rows=db['rows'].astype(float)
    assert list(db['columns'][7:11])==['left','top','right','bottom']
    w=rows[:,7]+rows[:,9];he=rows[:,8]+rows[:,10]
    S,L=np.minimum(w,he),np.maximum(w,he)
    assert S.min()>0
    q=rows[:,4]
    assert min(q)>=0
    fg=L>=4*S
    gap=fg*q*(1/(S+1)-1/(L+1))
    along=fg*q/(L+1)
    masses=[];remain=1.
    for t in range(len(steps),0,-1):
        a,b=steps[t-1]
        if a<lo:break
        hits=(rows[:,0]>=a-lo)&(rows[:,0]<=b-lo)
        d=.9999*(1-math.exp(-t/2000))
        masses.append(dict(update=t,start=a-lo,end=b-lo,ema=remain*(1-d),excess=float(gap[hits].sum()),
                 along=float(along[hits].sum()),quality=float(q[hits].sum()),thin=float(q[hits&fg].sum())))
        remain*=d
    masses.reverse()
    return masses,remain
def report(mode):
    assert mode in ('write','verify','preview')
    deps=[Path(__file__),REPORT/'轨迹检查预设.md',ROOT/'.venv/Lib/site-packages/ultralytics/engine/trainer.py',ROOT/'.venv/Lib/site-packages/ultralytics/utils/torch_utils.py']
    text=['# 有多少优化状态参与了直接平均','',
          '[预设与定义](轨迹检查预设.md) · [逐步记录](mass.csv) · [重算](../../scripts/exposure/history.py)','',
          'NEU 训练轨迹。有效状态数按每个状态直接权重之和的平方除以权重平方和。等权即完整步数。末次占比是原生指数平均中最后一个状态的直接份额，未观测前缀权重在原始汇总中另列。','',
          '|种子|轮|完整步数|末次占比|原指数|全部质量|细长质量|长侧|短侧超额|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    allrows=[];reports=[];ok=[]
    for s in (42,43,44):
        p=ROOT/f'runs/tv_neu_isotropic_s{s}'
        m=json.loads((p/'record.json').read_bytes())
        a=m['spec']['recipe']
        assert m['status']=='completed' and [a[k] for k in ['batch','nbs','warmup_epochs','epochs']]==[16,64,2,60]
        deps.append(p/'record.json')
        for e in (5,20,50):
            file=p/f'assignment/epoch{e:03}.npz';deps.append(file)
            with np.load(file) as db:v,rem=inspect(db,e)
            allrows.extend(dict(seed=s,epoch=e,**r) for r in v)
            n=len(v)
            keys=['ema','quality','thin','along','excess']
            stats={k:size([r[k] for r in v]) for k in keys}
            assert abs(sum(r['ema']for r in v)+rem-1)<1.e-10
            reports.append(dict(seed=s,epoch=e,steps=n,summary=stats,last=v[-1]['ema'],unobserved=rem))
            text.append(f"|{s}|{e}|{n}|{v[-1]['ema']:.2%}|"+'|'.join('%.3f'%stats[k]for k in keys)+'|')
            if e==50:ok.append(stats['ema']<n/4 and stats['excess']>n/2)
    text+=['','条件'+('满足' if all(ok) else '未满足')+'。只反映训练轨迹上的信号分布，不能判断相对于等权平均、原版或已提交版的精度。直接混合的状态数不反映梯度记忆的时长。']
    if mode!='preview':
        buf=io.StringIO();wr=csv.DictWriter(buf,fieldnames=allrows[0],lineterminator='\n');wr.writeheader();wr.writerows(allrows)
        deps.extend([output('mass.csv',buf.getvalue(),mode=='verify'),output('轨迹检查结果.md','\n'.join(text)+'\n',mode=='verify')])
        output('steps.json',json.dumps(dict(evidence=all(ok),fields=reports,files={f.relative_to(ROOT).as_posix():h(f) for f in deps}),indent=2,ensure_ascii=False)+'\n',mode=='verify')
    print('pass',ok,'last epoch 50',text[-3])
if __name__=='__main__':report(sys.argv[1])
