"""Independent post-publication comparison of pre-existing states. No training."""
from scripts.reassessment.replay import ROOT,RUNS,SUPP,STAMP,NEU,ORDER,LOCK,digest,read_json,verified,name_of
from scripts.visibility.statistics import review_data,table,save
from scripts.bootstrap import N_BOOT
from pathlib import Path
from statistics import mean
import json,sys
NAMES={'native':'原生 EMA','excess':'超额代价','flat':'轮内等权','length':'长边代价','r0':'原版 R0'}
def ident(ds,v,s):
    assert ds=='neu'
    return f'neu_r0_s{s}' if v=='r0' else name_of(f'xp_neu_excess_s{s}',v)
def collect():
    verified()
    proof={}
    curves=[]
    for method in ORDER:
        for source in NEU:
            name=name_of(source,method)
            path=SUPP/f'replay/{name}.json'
            tx=read_json(path)
            assert tx['source']==source and tx['method']==method and tx['lock']==digest(LOCK)
            assert tx['supplement']==digest(STAMP) and tx['additional_updates']==0
            assert all(digest(ROOT/k)==h for k,h in tx['files'].items())
            assert [v['epoch'] for v in tx['curve']]==list(range(1,61))
            chosen=max(tx['curve'],key=lambda a:(a['fitness'],a['epoch']))
            assert chosen==tx['selection']
            if method!='excess':
                r=read_json(RUNS/name/'record.json')
                assert r['source']==source and r['selection']==chosen['epoch'] and r['epochs']==0
            proof[name]=dict(selection=chosen['epoch'],fitness=chosen['fitness'],seconds=tx['seconds'],receipt=digest(path))
            curves.extend(dict(name=name,epoch=e['epoch'],fitness=e['fitness']) for e in tx['curve'])
    return proof,curves
def write(mode):
    assert mode in ('write','verify')
    verify=mode=='verify'
    proof,records=collect()
    out=SUPP/'neu'
    out.mkdir(exist_ok=True)
    if not verify:assert not (out/'comparison.json').exists()
    classes,models,targets,thresholds=[],[],[],[]
    summary=review_data('neu',['r0',*ORDER],classes,models,targets,thresholds,run_name=ident,main='excess',
                        extra=[(v,'r0') for v in ORDER[1:]]+[('flat','native'),('length','flat')])
    for seed in (42,43,44):
        group=[a for a in models if a['seed']==seed and a['variant']!='r0']
        assert len(group)==4 and len(set(a['initial']for a in group))==1
        assert len(set(a['parameters']for a in group))==1
    c=summary['contrasts']
    passes=all(c['excess-'+k]['paired']['slender']['delta_pp']>0 for k in ORDER[1:]) and c['excess-native']['paired']['all']['delta_pp']>=0
    summary.update(eligible=passes,proof=proof,lock=digest(STAMP),analysis=digest(Path(__file__)))
    for file,rows in [('models',models),('classes',classes),('targets',targets),('thresholds',thresholds),('selection',records)]:
        table(file+'.csv',rows,verify,out)
    def fmt(d):
        return ('%+.3f [%+.2f, %+.2f]'%(d['delta_pp'],*d['ci95_pp']))
    msg=['# NEU 同轨迹读数的追加核查','',
        '[追加核查口径](../追加核查.md) · [原决定](../../exposure/NEU投入决定.md) · [逐次权重](models.csv) · [逐轮选权](selection.csv) · [分类贡献](classes.csv) · [逐框结果](targets.csv) · [完整记录](comparison.json)','',
        '这是在知道公开版 NEU 结果之后追加的归因检查。保留原研究停止记录。720 轮次的读取来自三次已有训练，每条优化轨迹只有 60 轮。无新增参数更新。先重放三次主方法，再比较相同训练、相同初始权重、相同教师和相同更新序列下的读数。','',
        '|方法|全类最优轮 42 / 43 / 44|细长 AP50–95，%|全类 mAP50–95，%|去划痕细长，%|','|---|---|---:|---:|---:|']
    for key in ('r0',*ORDER):
        epochs='原档' if key=='r0' else ' / '.join(str(proof[name_of(q,key)]['selection'])for q in NEU)
        msg.append('|'+NAMES[key]+'|'+epochs+'|'+'|'.join('%.3f'%summary['means'][key][m]for m in ('slender','all','without'))+'|')
    msg.extend(['','## 差值与来源配对区间','',
        '正值表示前者较高。细长按原图框长短比至少 4 和组内真值类别数量加权，整体为六类宏平均。以下均为百分点，区间由相同 144 张验证图配对重采 '+str(N_BOOT)+' 次得到。删一指删去任意一个种子后剩余两次均值的最小值。','',
        '|前者减后者|三次细长差|细长均差及 95% 区间|细长删一|全类均差及 95% 区间|去划痕均差及 95% 区间|','|---|---|---:|---:|---:|---:|'])
    for k,v in c.items():
        p=v['paired'];thin=p['slender'];d=thin['seed_deltas_pp']
        msg.append('|'+' 减 '.join(NAMES[z] for z in k.split('-'))+'|'+' / '.join('%+.3f'%a for a in d)+'|'+fmt(thin)+'|%+.3f|'%mean(sorted(d)[:2])+fmt(p['all'])+'|'+fmt(p['without'])+'|')
    msg+=['','## 结论','',
          ('本次具备继续核验跨库迁移的方向性证据。' if passes else '未满足追加核查的投入条件。暂不为超额代价累积投入 GC10 训练。'),
          '相对原版的差值包含母模型、训练时间、压缩结构、P4 编码和恢复损失的共同变化。原生 EMA 对照才隔离整个平均策略。轮内等权以及长边代价对照进一步检验短向加权。不同读数按同一全类规则选轮，选中轮次可能不同。区间不能排除重复使用同一开发集的选择影响。','']
    save(out/'同轨迹复核.md','\n'.join(msg).encode('utf8'),verify)
    save(out/'comparison.json',json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False).encode('utf8'),verify)
    print('NEU',mode,passes,[(x,fmt(c['excess-'+x]['paired']['slender']))for x in ORDER[1:]],flush=True)
if __name__=='__main__':write(sys.argv[1])
