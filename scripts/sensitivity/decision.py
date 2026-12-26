"""Compare complete candidate arms against the frozen five-seed NEU reference."""
import sys, yaml, io
from pathlib import Path
import numpy as np
from scripts.sensitivity.joint import (ROOT,RUNS,js,sha,ROLES,FIVE,SEEDS,SEED,DRAW,N_BOOT,check_out,measure,compare,serial)
from scripts.sensitivity.baseline import BASE,CACHE,close
from scripts.sensitivity.r0_mean import csvout
CONFIG=ROOT/"configs/protocol/r0_five_seed.yaml"
REF=BASE/"r0_stats.json"
KEYS=("slender","all")
BUDGET=(2591010,6504960000)

def validate_protocol():
    c=yaml.safe_load(CONFIG.read_text("utf8"))
    assert c["dataset"]=="neu" and c["baseline_seeds"]==list(FIVE)
    assert not c["test_access"] and not c["cr7_access"] and not c["pair_training_seeds"]
    assert c["minimum_candidate_seeds"]==3 and c["bootstrap_replicates"]==N_BOOT==5000
    assert c["selection_reports"]==list(ROLES) and c["primary_checkpoint"]=="best"
    assert c["threshold"]==dict(basis="baseline_best_slender_sample_sd",ddof=1,multiplier=1.,
        overall_delta_min=0,directional_support="slender_joint_lower_gt_zero")
    assert c["source_rng"]==SEED and c["seed_rng"]==DRAW and c["leave_one_seed_out"]=="robustness_only"
    assert c["lightweight"]==dict(parameters_reduction_min=.25,gflops640_unfused_reduction_min=.25)
    r=js(REF)
    assert r["seeds"]==list(FIVE) and len(r["records"])==10
    for p,h in r["code"].items():assert sha(ROOT/p)==h,p
    for role in ROLES:
        saved=reference_array(role)
        assert saved.shape==(5,5001,2)
        z=compare(saved)
        for k in KEYS:
            for t,value in z[k].items():np.testing.assert_allclose(r["summary"][role][k][t],value,rtol=0,atol=1.e-11)
    return r

def reference_array(role):
    a=CACHE/f"neu_r0_{role}.npy"
    assert js(REF)["summary"][role]["cache"]==sha(a)
    return np.load(a,allow_pickle=False)

def rules(d,obs):
    x=d["best"]["slender"];y=d["best"]["all"]
    savings=[100*(1.-max(r[k] for r in obs)/b)for k,b in zip(("parameters","ops"),BUDGET)]
    ok=min(savings)>=25 and x["value"]>=x["baseline_sd"] and y["value"]>=0
    return dict(magnitude_pass=bool(ok),direction_supported=bool(ok and x["joint95"][0]>0),
           cost_reduction=savings,overall_negative_in_interval=bool(y["joint95"][0]<0))
def fmt(r):
    x=r["results"]["best"]["slender"];y=r["results"]["best"]["all"]
    return "细长 {:+.4f} {}，总体 {:+.4f} {}，幅度 {}，细长方向支持 {}".format(
       x["value"],close(x["joint95"]),y["value"],close(y["joint95"]),r["magnitude_pass"],r["direction_supported"])
def note(r,rows):
    x,y=r['cost_reduction']
    text=["# "+r["prefix"]+" 的 NEU 五种子参照复评","",
        "[预设](../../protocol/R0五种子比较预设.md) · [原版](../../protocol/五种子实测.md) · [逐次与成本](runs.csv) · [按类拆分](classes.csv) · [完整结果](decision.json)","",
        "复评仅使用 NEU 验证集。同一来源对齐，种子不配对。候选和 R0 分别对各自全部种子取均值。细长以原图 AR≥4 的各类真值数加权，六类为宏平均。百分数为 AP50–95，其差值与样本标准差均为百分点。","",
        "**"+fmt(r)+"**。差值后的区间同时重采样来源和训练种子。","",
        f"模型最高 {max(z['parameters']for z in rows):,} 个参数、未融合 640 预算 {max(z['ops'] for z in rows)/1e9:.7f} GFLOPs，分别减 {x:.3f}% 和 {y:.3f}%。未据此推断速度。学生使用同种子 R0 的 100 轮训练结果，再恢复 60 轮，教师与初始化成本另计。","",
        "|权重|指标|候选均值|候选 SD|R0 均值|R0 SD|均差|仅来源 95%|仅种子 95%|联合 95%|",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    for k in ROLES:
        for group in KEYS:
            z=r["results"][k][group]
            text.append(f"|{k}|{'细长'if group=='slender'else'六类'}|{z['mean']:.4f}|{z['sd']:.4f}|{z['baseline_mean']:.4f}|{z['baseline_sd']:.4f}|{z['value']:+.4f}|{close(z['source95'])}|{close(z['seed95'])}|{close(z['joint95'])}|")
    text+=["","|种子|入选轮|最佳细长|最佳六类|末轮细长|末轮六类|秒|","|---|---:|---:|---:|---:|---:|---:|"]
    for z in rows:text.append("|{seed}|{best_epoch}|{best_slender:.4f}|{best_all:.4f}|{last_slender:.4f}|{last_all:.4f}|{seconds:.2f}|".format(**z))
    text+=["","## 稳健性诊断",""]
    for key in KEYS:
        z=r["results"]["best"][key]
        text.append(f"最佳权重{'细长'if key=='slender'else'六类'}差值，候选按序各删一个为 "+", ".join(f"{i:+.3f}"for i in z["drop_one"])+" 点。原版按序各删一个为 "+", ".join(f"{i:+.3f}"for i in z["baseline_drop_one"])+" 点。")
    text+=["","正负波动不独立否决。单个种子不单独决定结果。对主张均值改善需按最佳权重同时达到细长一个原版标准差、全类不降、参数与计算量各降至少 25%。细长方向支持还要求联合区间下界大于 0。区间涵盖负值时，须保留下降可能性。末轮独立并列，不改选权。","",
           "训练种子数少，部分候选与基线共享母模型。区间是 5,000 次经验重采样的描述，没有校正同一验证集上反复比较的开发偏差。未访问测试集。"]
    return ("\n".join(text)+"\n").encode("utf8")

def confirm(report,variant,prefix,method):
    p=report/variant
    r=js(p/"decision.json")
    assert r["prefix"]==prefix and r["baseline"]==sha(REF) and r["study"]==sha(report/"study_lock.json")
    assert r["code"]==sha(Path(__file__)) and r["protocol"]==sha(CONFIG)
    for row in r["seeds"]:assert row["audit"]==sha(RUNS/row["name"]/(method+"_audit.json"))
    for role in ROLES:
        a=p/(role+".npy")
        assert sha(a)==r["curve"][role]
        assert serial(compare(np.load(a,allow_pickle=False),reference_array(role)))==serial(r["results"][role])
    assert all(r[key]==v for key,v in rules(r["results"],r["seeds"]).items())
    return r

def run(method,prefix,mode):
    assert mode in ("preview","write","verify") and prefix.split("_")[1]=="neu"
    base=validate_protocol()
    variant=prefix.split("_")[-1]
    report=ROOT/"reports"/method
    path=report/variant
    lock=report/"study_lock.json"
    desc=js(lock)
    assert desc["files"][CONFIG.relative_to(ROOT).as_posix()]==sha(CONFIG)
    assert desc["files"][REF.relative_to(ROOT).as_posix()]==sha(REF)
    assert desc["files"][Path(__file__).relative_to(ROOT).as_posix()]==sha(Path(__file__))
    ss=desc["spec"]["seeds"]
    assert len(set(ss))==len(ss)>=3
    rows=[];all_info=[];per_class=[]
    blocks={k:[]for k in ROLES}
    for s in ss:
        n=f"{prefix}_s{s}"
        assert n in desc["order"]
        f=RUNS/n
        receipt=f/(method+"_audit.json");t=js(receipt)
        assert t["name"]==n and t["lock"]==sha(lock)
        assert all(sha(ROOT/u)==h for u,h in t["files"].items())
        row=dict(name=n,seed=s,seconds=t["train_csv_s"],best_epoch=t["best_epoch"],epochs=t["epochs"],
                 parameters=t["parameters"],ops=t["ops"],audit=sha(receipt))
        for role,dir_ in (("best","validation"),("last","last_validation")):
            a,v=measure(n,role)
            assert v["name"]==n and v["role"]==role
            blocks[role].append(a);all_info.append(v)
            for k in ("all","slender","pred_count","weight"):row[role+"_"+k]=v[k]
            g=js(f/dir_/"metrics.json")["groups"]
            ctl=[js(RUNS/f"neu_r0_s{q}"/dir_/"metrics.json")["groups"] for q in FIVE]
            for k in KEYS:
                for c,item in g[k]["classes"].items():
                    if not item["n"]:continue
                    weight=item["n"]/64 if k=="slender"else 1/6
                    ref=float(np.mean([z[k]["classes"][c]["ap"]for z in ctl]))*100
                    val=100*item["ap"]
                    per_class.append(dict(seed=s,role=role,group=k,cls=c,targets=item["n"],weight=weight,
                                     candidate=val,r0_mean=ref,delta=val-ref,contribution=(val-ref)*weight))
            row[role+"_other"]=100*g["other"]["weighted_ap"]
            row[role+"_without_scratches"]=100*g["slender"]["without_dominant"]
            row[role+"_thin75"]=100*g["slender"]["weighted_ap75"]
            print(n,role,v["slender"],v["all"],flush=True)
        rows.append(row)
    results={};files={}
    for k in ROLES:
        block=np.stack(blocks[k]);b=reference_array(k)
        results[k]=compare(block,b)
        for endpoint in KEYS:
            actual=sum(e["contribution"]for e in per_class if e["role"]==k and e["group"]==endpoint)/len(ss)
            assert abs(actual-results[k][endpoint]["value"])<1.e-8
        buf=io.BytesIO();np.save(buf,block,allow_pickle=False)
        check_out(path/(k+".npy"),buf.getvalue(),mode)
        if mode!="preview":files[k]=sha(path/(k+".npy"))
    r=dict(study=sha(lock),code=sha(Path(__file__)),protocol=sha(CONFIG),baseline=sha(REF),seeds=rows,
        results=results,observations=all_info,curve=files,prefix=prefix,N=N_BOOT,**rules(results,rows))
    check_out(path/"runs.csv",csvout(rows),mode)
    check_out(path/"classes.csv",csvout(per_class),mode)
    check_out(path/"实训结果.md",note(r,rows),mode)
    check_out(path/"decision.json",serial(r),mode)
    if mode!="preview":confirm(report,variant,prefix,method)
    print(mode,fmt(r),flush=True)

if __name__=="__main__":
    run(*sys.argv[1:])
