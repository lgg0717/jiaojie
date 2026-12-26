"""Diagnostic on immutable xp assignments. All arithmetic in physical cells, reference boxes only."""
import csv,io,sys,hashlib,json,datetime
from pathlib import Path
import numpy as np
from scripts.attain.probe import COLS,SEEDS,EPOCHS
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/"reports/bandwidth"
LOCK=D/"dry_lock.json"
B=14.99
MODES=("span","fixed","tied")
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
ser=lambda x:(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
def save(p,buf,mode):
    if mode=="verify"or p.exists():assert p.read_bytes()==buf,p
    else:
        assert mode=="write"
        with p.open("xb")as f:f.write(buf)

def files():
    listing=[Path(__file__),D/"距离重分配.md",D/"刻度检查预设.md",ROOT/"models/regression.py",
             ROOT/"scripts/attain/probe.py",ROOT/"scripts/trace_train.py"]
    for s in SEEDS:
        d=ROOT/f"runs/xp_neu_excess_s{s}"
        f=d/"exposure_audit.json";a=read(f)
        listing.append(f)
        for e in EPOCHS:
            r=d/f"assignment/epoch{e:03d}.npz"
            assert sha(r)==a["files"][r.relative_to(ROOT).as_posix()]
            listing.append(r)
    return {p.relative_to(ROOT).as_posix():sha(p)for p in listing}

def span(x,h):
    s=x[:,:2]+x[:,2:]
    t=np.maximum(15,4*s[:,::-1])
    f=1.-(h[:,None]==16)*(2/3)*np.maximum(s-t,0)/np.maximum(1,s)
    return np.maximum(0,x*np.tile(f,(1,2)))
def change(x,h,key,inverse=False):
    if key=="span":return x.copy()
    s=x[:,:2]+x[:,2:]
    t=np.minimum(s[:,::-1],B)if key=="tied"else np.full_like(s,B)
    if inverse:
        u=np.where(2*s<=t,s/2,np.where(s<t,1.5*s-.5*t,s))
    else:
        u=np.where(4*s<=t,2*s,np.where(s<t,(2*s+t)/3,s))
    f=np.divide(u,s,out=np.ones_like(s),where=s>0)
    f[h==8]=1.
    return x*np.tile(f,(1,2))
def tv(a,b):
    a=a.clip(0,B);b=b.clip(0,B)
    x=np.minimum(a,b);y=np.maximum(a,b)
    i=np.floor(x);j=np.floor(y)
    result=np.where(j==i,y-x,np.where(j==i+1,1-np.minimum(x-i,j+1-y),1.))
    assert result.min()>=-1e-10 and result.max()<=1.00000001
    return result
def selftest():
    rng=np.random.default_rng(20261222)
    x=rng.uniform(0,25,(4096,4));x[:5]=[[0,0,0,0],[0,1,14.99,8],[6,1,2,1],[8,.002,52,0],[9,0,9,0]]
    stride=rng.choice([8,16,32],len(x))
    g=span(x,stride)
    for k in MODES:
        y=change(g,stride,k)
        np.testing.assert_allclose(change(y,stride,k,True),g,atol=1.e-10,rtol=0)
        assert not np.any((y>B)&(g<=B+0)&(y>B+1e-10))
    a=rng.uniform(-1,16,len(x));b=a+rng.normal(size=len(a))
    pdf=lambda v:np.maximum(0.,1.-abs(v.clip(0,B)[:,None]-np.arange(16)))
    np.testing.assert_allclose(tv(a,b),abs(pdf(a)-pdf(b)).sum(1)*.5,atol=1.e-12)
    return 4096

def check(seed,e):
    with np.load(ROOT/f"runs/xp_neu_excess_s{seed}/assignment/epoch{e:03d}.npz",allow_pickle=False)as v:
        assert list(v["columns"])==COLS
        arr=v["rows"]
    x=arr[:,7:11].astype(float)
    q=arr[:,4].astype(float);h=arr[:,2]
    assert set(h)<=set((8,16,32)) and np.isfinite(arr).all() and q.min()>=0
    n=len(q);a=np.arange(n)
    wh=x[:,:2]+x[:,2:]
    assert wh.min()>0
    dim=wh.argmin(1);thin=wh.max(1)>=4*wh.min(1)
    valid=x.min(1)>=0
    base=span(x,h)
    new={z:change(base,h,z)for z in MODES}
    gaps={};perturb={};flip={}
    for z,g in new.items():
        gaps[z]=float(abs(change(g,h,z,True)-base).max())
        assert gaps[z]<1.e-8
        v=g[:,:2]*base[:,2:]-g[:,2:]*base[:,:2]
        assert abs(v).max()<1.e-7
        flip[z]=int(((g>B+1.e-10)&(base<=B)).sum())
        assert flip[z]==0
        perturb[z]=abs(g.clip(0,B)-base.clip(0,B)).mean(1)
    results=[]
    for axis,d in (("short",dim),("long",1-dim)):
        total=np.zeros(n);acc={z:np.zeros(n)for z in MODES}
        size=wh[a,d]
        for f in (0,2):
            b=f+d
            for sign in (-1./20,1./19):
                other=x.copy()
                other[a,b]+=sign*size
                use=valid&(other[a,b]>=0)
                shape=(other[:,:2]+other[:,2:])[a,d]
                ratio=np.minimum(shape,size)/np.maximum(shape,size)
                assert abs(ratio[use]-.95).max()<1e-12
                total+=use
                changed=span(other,h)
                for z in MODES:
                    t=change(changed,h,z)
                    acc[z]+=tv(new[z][a,b],t[a,b])*use
        assert np.all(total[valid]>0)
        for level in (0,8,16,32):
            for label,grp in (("thin",thin),("regular",~thin)):
                sel=grp&((h==level)if level else True)
                keep=sel&valid
                if q[keep].sum()==0:continue
                row=dict(seed=seed,epoch=e,group=label,dimension=axis,stride=level,count=int(sel.sum()),valid=int(keep.sum()),
                         total_mass=float(q[sel].sum()),mass=float(q[keep].sum()))
                for z in MODES:
                    row[z]=float(np.sum(q[keep]*acc[z][keep]/total[keep])/row["mass"])
                    row[z+"_move"]=float(np.sum(q[keep]*perturb[z][keep])/row["mass"])
                results.append(row)
    return results,dict(seed=seed,epoch=e,rows=n,max_error=max(gaps.values()),extra_overflow=sum(flip.values()))

def run(mode):
    assert read(LOCK)["files"]==files()
    log=[];rows=[]
    for s in SEEDS:
        for e in EPOCHS:
            gy,b=check(s,e)
            log.append(b);rows.extend(gy)
    select=lambda s,c,axis:[r for r in rows if r["seed"]==s and r["group"]==c and r["dimension"]==axis and not r["stride"]]
    def avg(part,key):return sum(q[key]*q["mass"] for q in part)/sum(q["mass"]for q in part)
    out=[]
    doc=["# 标注边界改变到 IoU 0.95 时的回归目标变化","",
        "[模型公式](距离重分配.md) · [检查预设](刻度检查预设.md) · [逐层和逐轮](movement.csv) · [复算](../../scripts/bandwidth/dry.py)","",
        "NEU 原有训练轨迹第 1、5、20、50 轮，固定真实正位置，只重算 DFL 训练目标。总变差以百分数表示，扰动为非细长目标四个训练距离相对旧编码变化的平均绝对值，单位为格。原始负端点不计入两项均值。","",
        "|种子|细长位置|细长负端质量 %|短向原跨度|短向固定|短向条件|长向原跨度|长向条件|普通框固定扰动|普通框条件扰动|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SEEDS:
        thin=select(s,"thin","short");along=select(s,"thin","long");reg=select(s,"regular","short")
        val=[100*avg(thin,v)for v in MODES]+[100*avg(along,v)for v in ("span","tied")]+[avg(reg,z+"_move")for z in ("fixed","tied")]
        negative=100*(1-sum(x["mass"]for x in thin)/sum(x["total_mass"]for x in thin))
        out.append(dict(seed=s,values=val,valid=bool(val[2]>val[0] and val[-1]<val[-2]),negative=negative))
        count=sum(x["count"]for x in thin)
        doc.append(f"|{s}|{count:,}|{negative:.4f}|"+"|".join(f"{x:.5f}"for x in val)+"|")
    ok=all(x["valid"]for x in out)
    doc+=["",f"共有 {sum(b['rows'] for b in log):,} 个实际正位置。双精度最大逆变换误差 {max(b['max_error']for b in log):.3g} 格，新增越界端点为 0。","",
        ("满足事前刻度检查。" if ok else "未满足事前刻度检查，停止本方法。")+"这是标签的变化量，既不代表回归的理论精度上限，也不代表真实检测 AP。固定刻度参考保留，只有真实同预算训练才能确定条件变量是否改善精度。"]
    t=io.StringIO();w=csv.DictWriter(t,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    save(D/"movement.csv",t.getvalue().encode(),mode)
    save(D/"dry.json",ser(dict(lock=sha(LOCK),rows=log,results=out,proceed=bool(ok))),mode)
    save(D/"刻度检查.md",("\n".join(doc)+"\n").encode(),mode)
    print(mode,ok,out[0],flush=True)
if __name__=="__main__":
    action=sys.argv[1]
    if action=="start":
        assert not LOCK.exists()
        save(LOCK,ser(dict(files=files(),test=selftest(),time=datetime.datetime.now().astimezone().isoformat())),"write")
        run("write");run("verify")
    else:run(action)
