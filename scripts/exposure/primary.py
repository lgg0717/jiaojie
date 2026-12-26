"""Report main development endpoints as soon as a three-seed block is verified. Never start a control."""
import argparse,json
from pathlib import Path
from scripts.exposure.gate import ROOT,RUNS,REPORT,LOCK,DATA,SEEDS,status,digest,read_json
from scripts.exposure.summary import ident,LABELS,REFERENCE
from scripts.visibility.statistics import review_data,correct_family,table,save,label,MAIN,DOMINANT
from scripts.subspace.diagnose import BASE


def block(ds,st,verify):
    rows=[t for t in st["completed"] if t["dataset"]==ds and t["variant"]=="excess"]
    assert [t["seed"] for t in rows]==list(SEEDS)
    out=REPORT/"primary"/ds
    out.mkdir(parents=True,exist_ok=True)
    classes=[];each=[];truth=[];curves=[]
    methods=["r0","fullspan","isotropic","joint","plain","dual","excess"]
    info=review_data(ds,methods,classes,each,truth,curves,run_name=ident,main="excess")
    audits=[]
    for t in rows:
        end=RUNS/t["name"]/"exposure_audit.json"
        a=read_json(end)
        assert a["budget"]==t["budget"] and a["epochs"]==60
        audits.append(dict(name=t["name"],audit=digest(end),**{k:a[k] for k in
            ("parent","best_epoch","parameters","ops","budget","train_csv_s","calibration_s","frames","predictions")}))
    for k in MAIN:
        assert abs(info["contrasts"]["excess-r0"]["paired"][k]["delta_pp"]-st["means"][ds+"_excess"][k])<1.e-7
    data=dict(dataset=ds,study_lock=digest(LOCK),program=digest(Path(__file__)),audits=audits,
        accuracy_and_cost=bool(info["main_pass"] and all(t["budget"] for t in rows)),**info)
    for f,a in (("classes",classes),("models",each),("targets",truth),("thresholds",curves)):
        table(f+".csv",a,verify,folder=out)
    save(out/"endpoints.json",json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False).encode(),verify)
    print(ds,"three-seed accuracy and cost",data["accuracy_and_cost"])
    return data


def describe(out,ds,values,verify):
    lines=["# 短边超额代价累积的验证证据","","只使用同种子 R0、全宽跨度、普通蒸馏、已提交的短轴投影、双编码组和无迁移组作参照。各方法的逐种子差值次序为 42、43、44。每个库独立判断原图 AR≥4 组内真值数加权 AP50–95 和全类宏平均 mAP50–95。分数为百分数，差为百分点。最小两次均差表示分别删除每个种子后，两次平均差的最小值。该值只反映观测到的波动。",""]
    for z in values:
        key=z["dataset"]
        m=z["means"]
        ref=z["contrasts"]
        a=z["audits"][0]
        saving=[1-v/b for v,b in zip((a["parameters"],a["ops"]),BASE[key])]
        axes=[("slender","细长"),("all","总体"),("without","去主导类细长")]
        req=z["accuracy_and_cost"] and all(ref["excess-"+r]["paired"]["slender"]["delta_pp"]>0 for r in ("isotropic","joint"))
        dif=ref["excess-r0"]["paired"]["slender"]
        req=req and dif["delta_pp"]>=1 and sum(sorted(dif["seed_deltas_pp"])[:2])>0
        lines+=[f"## {key.upper()}","",f"该库原始目标{'通过' if z['accuracy_and_cost'] else '未通过'}，本轮额外主项条件{'通过' if req else '未通过'}。参数减少 {saving[0]:.3%}，未融合 640 计算量减少 {saving[1]:.3%}。","",
                "|参照|指标|参照|本次|42|43|44|均差及 95% 区间|最小两次均差|","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in ("r0","isotropic","joint","fullspan","plain","dual"):
            for k,title in axes:
                q=ref["excess-"+r]["paired"][k]
                delta=q["seed_deltas_pp"]
                s="|".join(f"{x:+.3f}" for x in delta)
                lines.append(f"|{LABELS[r]}|{title}|{m[r][k]:.3f}|{m['excess'][k]:.3f}|{s}|{label(q)}|{sum(sorted(delta)[:2])/2:+.3f}|")
        lines+=["",f"主导类为 {DOMINANT[key]}。各组先按同一图像或同一来源代理配对自助重采样 5,000 次，区间不涵盖多次开发选择。GC10 的焊缝线为工艺标记，不能把其提升外推到所有材料缺陷。","",
                f"[原始模型清单]({key}/models.csv) · [逐类]({key}/classes.csv) · [按阈值]({key}/thresholds.csv) · [逐真值]({key}/targets.csv) · [配对复算]({key}/endpoints.json)",""]
    lines+=["本组初值、教师来自同种子原版全宽 R0。学生恢复时加入 P4 跨度并继续使用普通特征迁移，按短向单格外移的超额代价对优化状态加权。历史普通迁移和短向模型的初值与教师来自全宽跨度，不能作为本次关闭主项。双编码组还使用第二份全宽权重。各组按总体最佳权重复评。多次使用同一验证集，区间不反映开发选择的不确定性。",""]
    save(out/("双库主结果.md" if len(values)==2 else "NEU主结果.md"),"\n".join(lines).encode(),verify)

def main(ds,verify):
    st=status(live=False)
    out=REPORT/"primary"
    if ds=="neu":
        d=[block(ds,st,verify)]
    else:
        assert ds=="gc10"
        a=read_json(out/"neu/endpoints.json")
        assert a["study_lock"]==digest(LOCK) and a["accuracy_and_cost"]
        d=[a,block(ds,st,verify)]
    describe(out,ds,d,verify)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("ds",choices=DATA)
    p.add_argument("mode",choices=("write","verify"))
    args=p.parse_args()
    main(args.ds,args.mode=="verify")
