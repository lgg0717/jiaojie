"""Symmetric within-epoch / between-epoch decomposition. No optimized or retrained states."""
from scripts.reassessment.replay import ROOT,RUNS,SUPP,STAMP,NEU,ORDER,LOCK,digest,read_json,verified,name_of,restore,agree
from scripts.reassessment.statistics import collect
from scripts.evaluate import torch,gzip,yaml,SPLITS,write_json,CaptureValidator,json,Path
from scripts.metrics import summarize,load_run
from scripts.visibility.statistics import coordinates,save,table
import sys,numpy as np
WORK=RUNS/'reassessment'/'matched_steps'
KEYS=('slender','all','without')
def values(report):
    g=report['groups']
    return 100*np.array([g['slender']['weighted_ap'],g['all']['macro_ap'],g['slender']['without_dominant']])
def score(name,run,spec,weights):
    dataset=spec['dataset']
    assert dataset=='neu' and spec['loss']=='span'
    record=dict(best_sha256=digest(weights))
    config = ROOT / "configs" / f"{dataset}.yaml"
    if digest(config) != spec["code_and_config"][config.relative_to(ROOT).as_posix()]:
        raise ValueError("Data config changed since training")
    cfg = yaml.safe_load(config.read_text("utf-8-sig"))
    if cfg["val"] != f"images/{SPLITS[dataset]}" or "test" in cfg:
        raise ValueError("Expected development split")
    args = dict(model=str(weights), data=str(config), mode="val", split="val", task="detect", imgsz=640,
                device="0", batch=8, rect=True, workers=0, plots=False, save_json=False, verbose=False,
                conf=0.001, iou=0.70, max_det=300, quantize=32, channels_last=False, augment=False)
    validator = CaptureValidator(dataset, spec["loss"], args=args, save_dir=run / "validation")
    validator(model=str(weights))
    frames = validator.frames
    assert len(frames) == len({frame["name"] for frame in frames}) == {"neu": 144, "gc10": 230}[dataset]
    assert sum(len(frame["targets"]) for frame in frames) == {"neu": 331, "gc10": 349}[dataset]
    names = [cfg["names"][i] for i in range(len(cfg["names"]))]
    saved = {
        "name": name, "dataset": dataset, "seed": spec["seed"], "names": names, "mode": spec["loss"],
        "sha256": record["best_sha256"], "arguments": args, "script_sha256": digest(Path(__file__)),
        "iou_thresholds": validator.iouv.tolist(), "frames": frames,
        "native_ap": validator.metrics.box.all_ap.tolist(),
    }
    output = run / "validation" / "predictions.json.gz"
    temp = output.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(saved, stream, separators=(",", ":"), allow_nan=False)
    temp.replace(output)
    report = summarize(saved)
    write_json(run / "validation" / "metrics.json", report)
    return report

def acquire(source,method,e,run):
    assert source in NEU and method in ORDER
    audit=read_json(RUNS/source/'exposure_audit.json')
    fp=RUNS/source/'weights/best.pt'
    assert digest(fp)==audit['files'][fp.relative_to(ROOT).as_posix()]
    weights=run/'diagnostic.pt'
    spec=read_json(RUNS/source/'record.json')['spec']
    data=restore(source,e,method,audit)
    if not weights.exists():
        ck=torch.load(fp,map_location='cpu',weights_only=False)
        m=ck.get('ema')
        if m is None:m=ck['model']
        m.half().load_state_dict(data,strict=True)
        torch.save(dict(model=m,ema=None,optimizer=None,epoch=-1,train_args=ck['train_args'],
                        version=ck.get('version'),source_detector=source,readout=method,readout_epoch=e),weights)
    agree(weights,data)
    return score(run.name,run,spec,weights)

def fixed(source,method,e,check=False):
    tag=f"{source}_{method}_e{e:03d}"
    run=WORK/tag
    proof=run/'proof.json'
    stats=run/'validation/metrics.json'
    trace=run/'validation/predictions.json.gz'
    if not proof.is_file():
        assert not check,tag
        run.mkdir(parents=True,exist_ok=True)
        acquire(source,method,e,run)
        write_json(proof,dict(epoch=e,method=method,source=source,files={
            p.relative_to(ROOT).as_posix():digest(p) for p in [run/'diagnostic.pt',trace,stats,ROOT/'scripts/evaluate.py',Path(__file__)]}))
    doc=read_json(proof)
    assert doc['source']==source and doc['epoch']==e and doc['method']==method
    assert all(digest(ROOT/f)==h for f,h in doc['files'].items())
    with gzip.open(trace,'rt',encoding='utf8') as f:record=json.load(f)
    old=load_run(source)
    assert coordinates(old)==coordinates(record)
    assert all(record['arguments'][k]==v for k,v in old['arguments'].items() if k!='model')
    result=read_json(stats)
    assert json.loads(json.dumps(summarize(record)))==result
    print(tag,'matched',values(result),flush=True)
    return values(result),digest(proof)

def main(mode):
    assert mode in ('write','verify')
    check=mode=='verify'
    torch.set_num_threads(2)
    proofs,curves=collect()
    seen={};rows=[]
    epochs=lambda q:proofs[q]['selection']
    def get(q,m,e):
        key=q,m,e
        if key not in seen:seen[key]=fixed(q,m,e,check)
        return seen[key][0]
    def v(q):return values(read_json(RUNS/q/'validation/metrics.json'))
    assert np.allclose(get(NEU[0],'excess',epochs(NEU[0])),v(NEU[0]),atol=1.e-9,rtol=0)
    for m in ORDER[1:]:
        for q in NEU:
            r=name_of(q,m)
            a,b=epochs(q),epochs(r)
            aa,bb=v(q),v(r)
            ab,ba=(aa,bb) if a==b else (get(q,'excess',b),get(q,m,a))
            direct=.5*((aa-ba)+(ab-bb))
            selection=.5*((aa-ab)+(ba-bb))
            np.testing.assert_allclose(direct+selection,aa-bb,atol=1.e-11)
            for j,k in enumerate(KEYS):
                rows.append(dict(reference=m,source=q,metric=k,a=a,b=b,Aa=aa[j],Ba=ba[j],Ab=ab[j],Bb=bb[j],
                                 direct=direct[j],selection=selection[j],total=aa[j]-bb[j]))
    folder=SUPP/'neu'
    folder.mkdir(exist_ok=True)
    table('crossed.csv',rows,check,folder)
    receipt=dict(rule=digest(SUPP/'选轮分解预设.md'),readouts=proofs,independent={str(k):v[1] for k,v in seen.items()})
    save(folder/'crossed.json',json.dumps(receipt,indent=2).encode(),check)
    msg=['# 同一训练轨迹上选轮与权重各占多少','','[分解定义](../选轮分解预设.md) · [全部交叉分数](crossed.csv) · [程序](../../../scripts/reassessment/selection.py)','',
         '已在原主方法种子 42 最佳轮做张量还原和相同复评，精度与原记录一致。每项按两种分解次序等权平均。下表为 42、43、44 三次平均百分点，正值表示超额代价更高。','',
         '|参照|指标|同轮权重差|选轮差|合计|选轮不同次数|','|---|---|---:|---:|---:|---:|']
    for m in ORDER[1:]:
        for k,t in zip(KEYS,('细长','六类','细长去划痕')):
            picked=[r for r in rows if r['reference']==m and r['metric']==k]
            assert len(picked)==3
            msg.append(f'|{m}|{t}|'+ '|'.join('%+.4f'%np.mean([r[key] for r in picked])for key in ('direct','selection','total'))+'|'+str(sum(r['a']!=r['b']for r in picked))+' / 3|')
    msg+=['',f'共额外重建并复评 {len(seen)} 个模型状态，包括一次原读数核验，无额外训练或新选轮。所有结果来自同一验证集。','']
    save(folder/'选轮分解.md','\n'.join(msg).encode('utf8'),check)
if __name__=='__main__':main(sys.argv[1])
