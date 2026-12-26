"""Supplementary NEU R0 seeds 45/46 under the frozen original recipe."""
import argparse,csv,hashlib,json,os,platform,shutil
from pathlib import Path
from scripts.train import SteelTrainer,digest,write_json,timestamp,progress,torch,ultralytics,yaml,ROOT,RUNS
from scripts.status import history,METRIC

def run(seed):
    name=f'neu_r0_s{seed}'; run=RUNS/name
    if run.exists():
        raise FileExistsError(run)
    config=ROOT/'configs/steel.yaml'; data_path=ROOT/'configs/neu.yaml'; pretrained=ROOT/'weights/yolo11n.pt'
    ledger=json.loads((ROOT/'evidence/baseline.json').read_text('utf-8-sig'))
    if digest(pretrained)!=ledger['weights']['weights/yolo11n.pt']: raise RuntimeError('pretrained hash mismatch')
    data=yaml.safe_load(data_path.read_text('utf-8-sig'))
    if Path(data['path']).resolve()!=ROOT/'data/neu' or data['train']!='images/train' or data['val']!='images/val' or 'test' in data: raise RuntimeError('split mismatch')
    recipe=yaml.safe_load(config.read_text('utf-8-sig'))
    if recipe['split']!='val' or recipe['epochs']!=100: raise RuntimeError('recipe mismatch')
    files=[config,data_path,Path(__file__),ROOT/'scripts/train.py',ROOT/'models/steel.py',ROOT/'scripts/trace_train.py']
    spec={'dataset':'neu','architecture':'r0','loss':'base','seed':seed,'recipe':recipe.copy(),'pretrained':digest(pretrained),
          'code_and_config':{p.relative_to(ROOT).as_posix():digest(p) for p in files},
          'splits':{k:v['split_manifest_sha256'] for k,v in ledger['splits'].items() if k.startswith('neu_')}}
    run.mkdir()
    for p in files:
        archived=RUNS/'sources'/spec['code_and_config'][p.relative_to(ROOT).as_posix()]/p.name
        if not archived.is_file(): archived.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,archived)
        if digest(archived)!=archived.parent.name: raise RuntimeError('archive hash')
    meta={'spec':spec,'started':timestamp(),'python':platform.python_version(),'ultralytics':ultralytics.__version__,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'status':'running','pid':os.getpid()}
    write_json(run/'record.json',meta)
    recipe.update(project=str(RUNS),name=name,exist_ok=True,data=str(data_path),model='yolo11n.yaml',pretrained=str(pretrained),seed=seed)
    try:
        torch.set_num_threads(2)
        trainer=SteelTrainer('r0','base',recipe,packed_gc10=False)
        if trainer.save_dir.resolve()!=run: raise RuntimeError('output mismatch')
        trainer.add_callback('on_model_save',progress)
        from scripts.trace_train import attach; attach(trainer); trainer.train()
        with trainer.csv.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        if [int(r['epoch']) for r in rows]!=list(range(1,101)): raise RuntimeError('incomplete history')
        meta.update(status='completed',finished=timestamp(),epochs=100,best_sha256=digest(trainer.best),last_sha256=digest(trainer.last),best_fitness=float(trainer.best_fitness))
    except BaseException as e:
        meta.update(status='interrupted',error=repr(e),stopped=timestamp()); raise
    finally: write_json(run/'record.json',meta)
    print(timestamp(),name,'complete',meta['best_sha256'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('seed',type=int,choices=(45,46)); run(ap.parse_args().seed)
