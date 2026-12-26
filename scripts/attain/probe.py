"""Fixed-axis attainable IoU sets, with an independent four-segment construction."""
import numpy as np,csv,io,json,sys,hashlib
from datetime import datetime
from statistics import mean
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REP=ROOT/"reports/attain"
LOCK=REP/"probe_lock.json"
SEEDS=(42,43,44)
EPOCHS=(1,5,20,50)
ARMS=("tv_neu_isotropic","tv_gc10_isotropic","xp_neu_excess")
COLS="batch item stride class quality anchor_x anchor_y left top right bottom pred_left pred_top pred_right pred_bottom".split()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def asbytes(x):
    return (json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
def put(p,b,verify):
    if verify:assert p.read_bytes()==b,p
    else:
        with p.open("xb")as h:h.write(b)

def files():
    paths=[Path(__file__),REP/"诊断预设.md",REP/"可达域推导.md",ROOT/"scripts/trace_train.py",ROOT/"models/regression.py"]
    for arm in ARMS:
        for s in SEEDS:
            k=ROOT/f"runs/{arm}_s{s}"
            f=k/("exposure_audit.json"if arm.startswith("xp_")else"transverse_audit.json")
            paths.append(f)
            known=read(f)["files"]
            for e in EPOCHS:
                p=k/f"assignment/epoch{e:03d}.npz"
                assert known[p.relative_to(ROOT).as_posix()]==sha(p)
                paths.append(p)
    return {p.relative_to(ROOT).as_posix():sha(p)for p in paths}

def one_axis(v):
    return v[:,0]+v[:,1]

def intersection(a,b):
    return np.minimum(a,b).sum(1).clip(0.)

def joint(y,z,g,h):
    area=intersection(y,z)*intersection(g,h)
    return area/(one_axis(y)*one_axis(g)+one_axis(z)*one_axis(h)-area)

def segment_distance(error,r_in,r_out):
    # Four signed vertices of the true feasible set. No KKT assumptions.
    zeros=np.zeros_like(r_in)
    points=[np.column_stack(p)for p in ((r_in,zeros),(zeros,r_in),(-r_out,zeros),(zeros,-r_out))]
    best=np.full(len(error),np.inf)
    for a,b in zip(points,points[1:]+points[:1]):
        direction=b-a
        t=((error-a)*direction).sum(1)/(direction**2).sum(1).clip(1e-50)
        point=a+t.clip(0,1)[:,None]*direction
        best=np.minimum(best,np.linalg.norm(error-point,axis=1))
    return best

def project(err,h,i,t):
    B=i-t*(1+h-i)
    # Ignore rounding at exact threshold equality only, double precision throughout.
    ok=B>=-1e-12
    b=np.maximum(B,0.)
    w=np.where(err>=0.,(b+t)[:,None],(t*h)[:,None]).clip(1e-20)
    v=abs(err);c=w*v
    lmb=np.maximum(0,np.maximum((c.sum(1)-b)/(w*w).sum(1),((c-b[:,None])/(w*w)).max(1)))
    move=np.minimum(v,w*lmb[:,None])
    active=ok&(c.sum(1)>b+1.e-12)
    move[~active]=0.
    delta=np.linalg.norm(move,axis=1)
    radial=np.linalg.norm(err,axis=1)*(1.-b/c.sum(1).clip(1.e-20)).clip(0.,1.)
    radial[~active]=0.
    return ok,active,delta,radial,err-np.sign(err)*move,b

def measure(g,p,f,h,t):
    # g and p are the two adjustable distances, f and h are held fixed.
    width=one_axis(g);length=one_axis(f)
    pred_len=one_axis(h)/length
    inter=intersection(f,h)/length
    err=(g-p)/width[:,None]
    before=joint(g,p,f,h)
    ok,on,delta,radius,point,b=project(err,pred_len,inter,t)
    perfect=joint(g,g,f,h)
    assert not np.any((ok!=(perfect>=t))&(abs(perfect-t)>1.e-10))
    assert not np.any((on!=(ok&(before<t)))&(abs(before-t)>1.e-10))
    assert np.all(delta<=radius+1.e-10)
    # Reconstruct projected boxes in original units, check area equality.
    adjusted=g-width[:,None]*point
    after=joint(g,adjusted,f,h)
    assert (one_axis(adjusted)>=-1.e-10).all()
    assert np.all(after[ok]>=t-1.e-10)
    gap=abs(after[on]-t).max(initial=0.)
    assert gap<1.e-10
    two=segment_distance(err[on],b[on]/(b[on]+t),b[on]/(t*pred_len[on]))
    diff=abs(two-delta[on]).max(initial=0.)
    assert diff<1.e-10
    return ok,on,delta,radius,max(gap,diff)

def unit():
    r=np.random.default_rng(20261221)
    n=4096
    g,f=(r.uniform(.25,5,(n,2))for _ in range(2))
    z=g+r.uniform(-.9,.9,(n,2))*g
    y=f+r.uniform(-.5,.5,(n,2))*f
    z[0]=g[0];y[0]=f[0]
    z[1]=[30.,1.];y[1]=f[1]
    z[2]=[-9.,10.];y[2]=f[2]
    g[3]=f[3]=[1.,1.];y[3]=[2.,2.];z[3]=[.1,1.2]
    z[4]=[0.,0.];y[4]=f[4]
    y[5]=[0.,0.]
    best=0.
    for k in range(50,96,5):
        a=measure(g,z,f,y,k/100.)
        best=max(best,a[-1])
        assert not a[1][0] and a[1][1:3].all() and a[1][4] and not a[0][5]
        if k==50:assert a[0][3] and abs(a[2][3]-np.linalg.norm([.45,.1]))<1.e-10
        else:assert not a[0][3]
    return best

def counts(arm,s,e):
    path=ROOT/f"runs/{arm}_s{s}/assignment/epoch{e:03d}.npz"
    with np.load(path,allow_pickle=False)as z:
        assert list(z["columns"])==COLS and int(z["epoch"])==e
        a=z["rows"]
    assert np.isfinite(a).all()and np.all(a[:,4]>=0.)
    x=a[:,7:11].astype(np.float32)
    size=x[:,:2]+x[:,2:]
    keep=(size.min(1)>0)&(size.max(1)>=4*size.min(1))
    u=np.where(keep)[0];d=size[u].argmin(1)
    v=a.astype(float);q=v[u,4]
    dist=lambda offset,axis:np.column_stack((v[u,offset+axis],v[u,offset+axis+2]))
    g,p,f,h=dist(7,d),dist(11,d),dist(7,1-d),dist(11,1-d)
    assert min(one_axis(p).min(),one_axis(h).min())>=0
    before=joint(g,p,f,h)
    total=lambda x:float(np.sum(q*x))
    for k in range(50,96,5):
        t=k/100
        ok,short,m,rad,b=measure(g,p,f,h,t)
        ok2,long,m2,rad2,b2=measure(f,h,g,p,t)
        success=before>=t-1.e-12
        # Disjoint partition of missed sites, including those for which either single-axis operation can suffice.
        only_s=~success&ok&~ok2;only_l=~success&ok2&~ok
        either=~success&ok&ok2;blocked=~success&~ok&~ok2
        assert not np.any((short!=(only_s|either))&(abs(before-t)>1.e-10))
        assert not np.any((long!=(only_l|either))&(abs(before-t)>1.e-10))
        row=dict(group=arm,seed=s,epoch=e,threshold=k,recorded=len(a),slender=len(u),zero=int(sum(q==0)),mass=total(1.),
                 projection_error=float(max(b,b2)),minimum=total(m),radial=total(rad),other_minimum=total(m2),other_radial=total(rad2))
        for name,mask in zip(("passed","short_only","long_only","either","neither"),(success,only_s,only_l,either,blocked)):
            row[name+"_n"]=int(mask.sum())
            row[name]=total(mask)
        assert abs(sum(row[n]for n in ("passed","short_only","long_only","either","neither"))-row["mass"])<1e-5
        yield row

def aggregate(rows):
    f=lambda k:sum(r[k]for r in rows)
    return dict(short=100*(f("short_only")+f("either"))/f("mass"),
                long=100*(f("long_only")+f("either"))/f("mass"),
                minimum_reduction=100*(1-f("minimum")/f("radial")),
                already=100*f("passed")/f("mass"),both=100*f("either")/f("mass"),neither=100*f("neither")/f("mass"))
def main(task):
    test=unit()
    if task=="unit":print(test);return
    if task=="lock":
        put(LOCK,asbytes(dict(files=files(),time=datetime.now().astimezone().isoformat(),seeds=SEEDS,epochs=EPOCHS,train_only=True)),False)
        print(sha(LOCK));return
    assert task in ("write","verify")and files()==read(LOCK)["files"]
    verify=task=="verify"
    rows=[];summaries={}
    lines=["# 只调整一条轴能解决多少未过门槛的位置","",
           "[公式与文献](可达域推导.md) · [事前条件](诊断预设.md) · [逐组记录](thresholds.csv) · [复算](../../scripts/attain/probe.py)","",
           "每个位置对应十个整框 IoU 门槛。按实际分配质量加权。短轴可补和长轴可补都包括两边都能补的部分，分母为全部位置的十档质量。位移节省以径向回到合格区的距离为参照。","",
           "|训练轨迹|种子|细长正位置|已通过 %|短轴可补 %|长轴可补 %|两者都可 %|均不可 %|最短位移节省 %|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        seeds=[]
        for s in SEEDS:
            trial=[r for e in EPOCHS for r in counts(arm,s,e)]
            n=sum(v["slender"]for v in trial if v["threshold"]==50)
            z=aggregate(trial)
            seeds.append(z)
            rows.extend(trial)
            lines.append(f"|{arm}|{s}|{n}|"+'|'.join(f"{z[k]:.3f}"for k in ("already","short","long","both","neither","minimum_reduction"))+"|")
        m={k:mean(z[k]for z in seeds)for k in seeds[0]}
        m["passed"]=m["short"]>=10 and m["short"]>m["long"]and m["minimum_reduction"]>=5
        summaries[arm]=m
        lines.append(f"|{arm}|均值|—|"+'|'.join(f"{m[k]:.3f}"for k in ("already","short","long","both","neither","minimum_reduction"))+"|")
        print(arm,m["passed"],*[round(m[k],4) for k in ("short","long","minimum_reduction")],flush=True)
    ok=all(d["passed"]for d in summaries.values())
    mx=max(r["projection_error"]for r in rows)
    assert len(rows)==360
    lines.extend(["",f"双精度下用四条边逐段寻找最近点，再把位移写回坐标直接算整框交叠，最大偏差 {mx:.3g}。具体域边界上的舍入误差按 10⁻¹² 处理，检查上限 10⁻¹⁰。","",
        "通过预定可行性条件，可以准备独立训练。"if ok else"至少一项未达到预定量级，不进行此项训练。",
        "这些值以真值、分配和固定预测为条件。最近点利用了标签，几何上本来就不会远于径向回退。表中只度量差异有多大，不能当作预测定位已改善，更不能当作验证 AP。每一行合并 4 个训练轮次，三种子的重复视图及正位置相互关联。",""])
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=rows[0],lineterminator="\n");writer.writeheader();writer.writerows(rows)
    put(REP/"thresholds.csv",buf.getvalue().encode(),verify)
    put(REP/"门槛检查.md",("\n".join(lines)).encode(),verify)
    put(REP/"probe.json",asbytes(dict(lock=sha(LOCK),passed=ok,examples=4096,error=test,observed=mx,summary=summaries)),verify)
if __name__=="__main__":main(sys.argv[1])
