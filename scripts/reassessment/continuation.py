"""Did a modification beat the unmodified recovery pipeline? Join only prospectively locked main runs."""
import sys,io,csv,hashlib,json
from statistics import mean
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/"runs"
OUT=ROOT/"reports/reassessment"
STAGES={"repay":"长向缺失补图","sublattice":"短侧子格监督","rankstep":"短边梯度方向","spanpair":"双轴距离编码","rim":"长边对比残差分支"}
SEEDS=(42,43,44)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def delta(study,key,k):
    d=study["contrasts"][key]["paired"][k]
    assert d["n_valid"]==5000
    return d["delta_pp"],d["ci95_pp"],d["seed_deltas_pp"]


def number(x):
    return f"{x[0]:+.3f} [{x[1][0]:+.2f}, {x[1][1]:+.2f}]"


def table(rows):
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
    return buf.getvalue().encode()


def collect(ns,name):
    base=ROOT/"reports"/ns
    lock=read(base/"study_lock.json")
    assert lock["testing"]==False
    pref,ds,arm,seed=lock["order"][0].split("_")
    assert (ds,seed)==("neu","s42")
    folder=base/"results"
    report=read(folder/"results.json")
    assert report["lock"]==sha(base/"study_lock.json")
    study=report["datasets"]["neu"]
    traces={}
    with (folder/"thresholds.csv").open(encoding='utf-8-sig')as f:
        curves=list(csv.DictReader(f))
    def curve(run):
        z=[v for v in curves if v["name"]==run and v["group"]=="slender"]
        assert sorted(int(v['iou'])for v in z)==list(range(50,100,5))
        assert all(abs(float(v['ap'])+float(v['ordering_gap'])-float(v['upper']))<1.e-7 for v in z)
        return [mean(float(v[k])for v in z)for k in ('ap','upper','ordering_gap')]
    for j,s in enumerate(SEEDS):
        n=f"{pref}_neu_{arm}_s{s}"
        assert n in lock['order']
        h=RUNS/n
        apath=h/(ns+"_audit.json")
        audit=read(apath)
        cost=next(v for v in report['cost'] if v['name']==n)
        proof=base/'selection'/(n+'.json') if ns=='repay' else apath
        if ns=='repay':assert read(proof)['audit']==sha(apath)
        assert cost['proof']==sha(proof)
        assert audit['name']==n and audit['lock']==report['lock'] and audit['epochs']==60
        assert audit['frames']==144 and audit['budget']
        assert cost['psave']>=25 and cost['gsave']>=25
        variants={'run':n,'r0':f'neu_r0_s{s}','off':f'xr_neu_flat_s{s}','published':f'xp_neu_excess_s{s}'}
        measures={}
        for kind,r in variants.items():
            p=RUNS/r/'validation/metrics.json'
            a=read(p)
            if kind=='run':
                assert audit['files'][p.relative_to(ROOT).as_posix()]==sha(p)
                assert a['sha256']==sha(h/'weights/best.pt')
            measures[kind]=[100*a['groups'][scope][k]for scope,k in [('slender','weighted_ap'),('all','macro_ap')]]
        row=dict(stage=ns,name=n,seed=s,selected=audit['best_epoch'],seconds=audit['train_csv_s'],
                 frames=audit['frames'],predictions=audit['predictions'],parameters=cost['parameters'],ops=cost['ops'],
                 original_locked=report['lock'],audit=sha(apath),linked_proof=cost['proof'],slender=measures['run'][0],overall=measures['run'][1])
        for kind in ('r0','off','published'):
            for k,m in enumerate(('slender','all')):
                value=measures['run'][k]-measures[kind][k]
                assert abs(delta(study,arm+'-'+kind,m)[2][j]-value)<1.e-7
                row[kind+'_'+m]=value
        x,y=curve(n),curve(variants['off'])
        row['upper_change']=x[1]-y[1];row['gap_change']=x[2]-y[2]
        assert abs(row['upper_change']-row['gap_change']-row['off_slender'])<1.e-6
        traces[s]=row
    def comp(tag,k='slender'):return delta(study,arm+'-'+tag,k)
    def avg(k):return mean(x[k]for x in traces.values())
    a=comp("r0")
    min2=mean(sorted(a[2])[:2])
    go=all(study['investment'].values())
    ok=a[0]>0 and comp("r0","all")[0]>=0
    result='进入下一步'if go else ('均值过，未追加算力'if ok else '未过均值')
    line=f"|[{name}](../{ns}/results/实训结果.md)|{number(a)}|{number(comp('r0','all'))}|{number(comp('off'))}|{min2:+.3f}|{result}|"
    line2=f"|{name}|{avg('off_slender'):+.3f}|{avg('upper_change'):+.3f}|{avg('gap_change'):+.3f}|{avg('published_slender'):+.3f}|"
    return list(traces.values()),line,line2


def main(action):
    assert action in ('preview','write','verify')
    runs=[];a=[];b=[]
    for ns,name in STAGES.items():
        if action=='preview' and not (ROOT/f'reports/{ns}/results/results.json').exists():continue
        data,x,y=collect(ns,name)
        runs+=data;a.append(x);b.append(y)
    print(len(runs),'trainings',round(sum(r['seconds']for r in runs),2),'seconds',flush=True)
    print(*b,sep='\n')
    if action=='preview':return
    n=sum(r['frames']for r in runs);t=sum(r['predictions']for r in runs)
    content=['# 从原版母模型恢复以后，主项能否单独带来提升','',
       '[此前 17 项开发记录](主项全表.md) · [公开版轮次分解](neu/选轮分解.md) · [本表逐次记录](recovery_runs.csv)','',
       f'下列 NEU 主组共 {len(runs)} 次完整神经网络训练、{60*len(runs)} 轮、{sum(r["seconds"]for r in runs)/3600:.3f} 小时，独立复评 {n:,} 图次、{t:,} 个预测。只统计表中主组。中断片段、初始化、原版母模型和其他数据集均不计入这些用时。配方是原版 100 轮按总体选权后，进行学生校准及 60 轮恢复，训练成本高于原版。','',
       '细长组用原图 AR≥4 的组内真值数加权 AP50–95，全类用六类宏平均 mAP50–95。对齐 42、43、44 三次，以未舍入分数判断。每列以百分点表示。括号为固定模型下 5,000 次配对来源重采的 95% 区间，不能覆盖反复开发和训练随机性。每次训练均达到参数量与未融合 640 GFLOPs 各降低 25% 的要求。','',
       '|方法|细长相对原版|总体相对原版|细长相对关闭|细长对原版最低两次平均|NEU 决定|','|---|---:|---:|---:|---:|---|',*a,'',
       '关闭项为同种子原版母模型经四核压缩后的等权恢复。长边对比残差分支共享这些参数和训练样本，额外增加 25,600 个参数。该项与关闭项的差值同时包含新增容量和初始化的作用，需同成本对照才能解释长边设计。公开的超额代价方案与关闭项复用同一训练轨迹，两种读取不重复计数。表中每项各自按总体选取最佳轮。若新方案仍输给关闭项，不能把相对原版的收益归给它。','',
       '## 已有命中数和排序分别变化了多少','',
       '保持每类、每个重叠门槛下的真实命中数，把命中全部排在误报之前，得到条件上限。排序损失等于该上限减实得。相对共同压缩起点的关闭项，实得差等于上限变化减排序损失变化。这里只作账面分解，定位、打分与抑制会互相影响。','',
       '|方法|细长实得差|条件上限变化|排序损失变化|相对公开版细长实得差|','|---|---:|---:|---:|---:|',*b,'',
       '全类与细长均值为主判断。为节省后续训练，另以细长至少提高一点、任意两次均差为正、胜过既有方案及相应关闭项等条件决定是否进入 GC10。逐类、单次种子和非细长组均未作为单独否决条件。']
    for f,data in [('同起点恢复核验.md',('\n'.join(content)+'\n').encode()),('recovery_runs.csv',table(runs))]:
        target=OUT/f
        if action=='write':
            with target.open('xb')as h:h.write(data)
        assert target.read_bytes()==data

if __name__=='__main__':main(sys.argv[1])
