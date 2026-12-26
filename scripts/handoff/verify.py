"""Verify this local transfer, without any optimizer, download, dataset scan outside development, or training."""
from __future__ import annotations
import argparse,os,sys,json,gzip,hashlib,math,zipfile
from pathlib import Path
from statistics import mean,stdev
ROOT=Path(__file__).resolve().parents[2]
CHECK=ROOT/'archive/checks'
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',
                  YOLO_CONFIG_DIR=str(ROOT/'runs/.ultralytics'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
def read(p):
    return json.loads((ROOT/p).read_bytes())
def sha(f):
    with open(f,'rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def check(q):
    assert not Path(q).is_absolute() and '..' not in Path(q).parts
    f=ROOT/q
    assert f.is_file() and f.resolve().is_relative_to(ROOT),q
    return f
def file_set(label):
    manifest=read(CHECK/(label+'.json'))
    if label=="active":
        for path,meta in read(CHECK/'relocated.json').items():
            assert manifest[path]==meta["previous"]
            manifest[path]=meta["live"]
    for name,h in manifest.items():
        assert sha(check(name))==h,name
    print('SHA256',label,len(manifest),flush=True)
    return len(manifest)
def transfer():
    import yaml
    frozen=read('archive/frozen/reports/bandwidth/study_lock.json')
    live=read('reports/bandwidth/study_lock.json')
    delta=live['relocation']
    assert delta['source_lock_sha256']==sha(check(delta['source_copy']))
    assert {k:v for k,v in live.items() if k not in ('relocation','files')}=={k:v for k,v in frozen.items() if k!='files'}
    assert set(frozen['files'])==set(live['files'])
    assert {k for k,h in frozen['files'].items() if live['files'][k]!=h}=={'configs/neu.yaml','configs/gc10.yaml'}
    for ds,valid,tr,va in [('neu','val',1296,144),('gc10','valid',1840,230)]:
        rel='configs/'+ds+'.yaml'
        a=check('archive/frozen/'+rel); b=check(rel)
        assert sha(a)==frozen['files'][rel] and sha(b)==live['files'][rel]
        old=yaml.safe_load(a.read_text('utf-8-sig'));new=yaml.safe_load(b.read_text('utf-8-sig'))
        old['path']=new['path']
        assert old==new and Path(new['path']).resolve()==ROOT/'data'/ds
        assert new['train']=='images/train' and new['val']=='images/'+valid and 'test' not in new
        for part,count in [('train',tr),(valid,va)]:
            img=ROOT/'data'/ds/'images'/part;labels=ROOT/'data'/ds/'labels'/part
            names={p.stem for p in img.glob('*.jpg')}
            assert len(names)==count and names=={p.stem for p in labels.glob('*.txt')},(ds,part,len(names))
    for name,h in live['files'].items():assert sha(check(name))==h,name
    assert not (ROOT/'runs/bw_neu_tied_s42').exists() or (ROOT/'runs/bw_neu_tied_s42/record.json').exists()
    print('Plan and data identity',len(live['files']),'files, two path-only changes',flush=True)
def names():
    selection=read(CHECK/'selection.json')
    cases=[s for row in selection['top'] for s in row['samples']]+selection['single']
    return [s['name']for s in cases]+['neu_r0_s'+str(i)for i in range(42,47)]+['gc10_r0_s'+str(i)for i in range(42,45)]+['cs_neu_shared_s'+str(i)for i in range(42,45)]
def readouts():
    from scripts.metrics import summarize
    selection=read(CHECK/'selection.json')
    known={s['name']:s for row in selection['top'] for s in row['samples']}
    known.update({s['name']:s for s in selection['single']})
    n=0;weight_count=0;scores={};frames=0
    for name in names():
        path=ROOT/'runs'/name
        metadata=read(path/'record.json')
        assert metadata['status']=='completed'
        for role,folder in [('best','validation'),('last','last_validation')]:
            weight=path/'weights'/(role+'.pt')
            assert sha(weight)==metadata[role+'_sha256']
            weight_count+=1
            metrics=path/folder/'metrics.json'
            if not metrics.exists():
                assert role=='last' and not name.startswith(('neu_r0_', 'cs_neu_'))
                continue
            cached=read(metrics)
            with gzip.open(path/folder/'predictions.json.gz','rt',encoding='utf8')as inp: data=json.load(inp)
            assert data['sha256']==cached['sha256']==metadata[role+'_sha256']
            assert data['name']==name and data['arguments']['split']=='val'
            assert len(data['frames'])==(144 if data['dataset']=='neu' else 230)
            recalculated=json.loads(json.dumps(summarize(data),allow_nan=False))
            assert recalculated==cached,(name,role)
            if role=='best':
                g=cached['groups']
                scores[name]=(100*g['slender']['weighted_ap'],100*g['all']['macro_ap'])
                if name in known:
                    assert known[name]['sha256']==data['sha256']
                    assert sha(metrics)==known[name]['metrics']
                    for i,k in enumerate(('slender','overall')):assert abs(known[name][k]-scores[name][i])<1e-9
            frames+=len(data['frames']);n+=1
    five=[scores['neu_r0_s'+str(s)][0]for s in range(42,47)]
    assert abs(stdev(five)-1.1254420404548982)<1.e-10
    assert abs(mean(five)-51.67934991035089)<1.e-10
    for row in selection['top']:
        for i,k in enumerate(('slender','overall')):
            assert abs(mean(scores[s['name']][i] for s in row['samples'])-row[k])<1.e-10
    print('Recomputed saved validation metrics',n,'frame records',frames,'verified weights',weight_count,flush=True)
    return dict(readouts=n,frame_records=frames,weight_hashes=weight_count)
def forward():
    from scripts.train import torch
    from ultralytics.nn.tasks import load_checkpoint
    import cv2
    torch.set_num_threads(2);cv2.setNumThreads(1)
    results={}
    with torch.inference_mode():
        for name in names():
            path=ROOT/'runs'/name
            meta=read(path/'record.json');ds=meta['spec']['dataset']
            imdir=ROOT/'data'/ds/'images'/('val'if ds=='neu' else 'valid')
            img=min(imdir.glob('*.jpg'))
            a=cv2.imread(str(img));assert a is not None
            a=cv2.resize(a,(640,640),interpolation=cv2.INTER_LINEAR)
            x=torch.from_numpy(a[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
            for role in ('best','last'):
                w=path/'weights'/(role+'.pt')
                assert sha(w)==meta[role+'_sha256']
                net=load_checkpoint(w,device=torch.device('cpu'),fuse=False)[0].eval().float()
                out=net(x)[0];assert torch.isfinite(out).all() and list(out.shape)==[1,(10 if ds=='gc10' else 6)+4,8400]
                results[name+'/'+role]=dict(image=img.name,output=list(out.shape),parameters=sum(p.numel()for p in net.parameters()))
                del net,out
    print('CPU FP32, 640 square, model load and finite output only',len(results),flush=True)
    return results
def check_next():
    import torch,ultralytics
    from scripts.bandwidth import check,gate,trial,series,audit,prepare
    from scripts.aperture import check as apcheck,gate as apgate,trial as aptrial,series as apseries,audit as apaudit
    from scripts.sensitivity.decision import validate_protocol
    from scripts.sensitivity.self_check import main
    torch.set_num_threads(2)
    assert Path(ultralytics.__file__).resolve().is_relative_to(ROOT/'.venv')
    assert Path(torch.__file__).resolve().is_relative_to(ROOT/'.venv')
    validate_protocol();main()
    gate.verify_lock()
    for s in (42,43,44):
        name=f'bw_neu_tied_s{s}'
        net,file,meta=prepare.restored(name,6)
        assert file.resolve().is_relative_to(ROOT)
        assert prepare.state_hash(net)==meta['initial_state_sha256']
        del net
    print('Checked protocol and three initializations. No optimization.',flush=True)
    return dict(torch=torch.__version__,ultralytics=ultralytics.__version__,seeds=[42,43,44])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true',help='Full checksums, metric reconstruction and CPU forward pass')
    p.add_argument('--receipt',action='store_true',help='Write a first, exclusive local verification receipt')
    flags=p.parse_args()
    assert not flags.receipt or flags.full
    assert sys.flags.optimize==0 and Path(sys.executable).resolve()==ROOT/'.venv/python.exe'
    assert Path.cwd().resolve()==ROOT
    used={}
    for label in ('active','imports','packs','documentation','development','environment') if flags.full else ('active','imports','documentation'):
        used[label]=file_set(label)
    transfer()
    result=dict(verified=used,root=str(ROOT),training=False,testing=False,initialization=check_next())
    if flags.full:
        from scripts.aperture.gate import pilot_files
        from scripts.sensitivity.last import checked_row
        from scripts.bandwidth.gate import verify_data
        result['pilot_files']=len(pilot_files())
        for s in range(42,47):
            assert checked_row(ROOT/f'runs/neu_r0_s{s}',verify=True)['stage']=='validated'
        for ds in ('neu','gc10'):verify_data(ds)
        result.update(readouts())
        result['cpu']=forward()
    if flags.receipt:
        with (ROOT/'reports/交接核验.json').open('x',encoding='utf8')as f:json.dump(result,f,indent=2,ensure_ascii=False)
    print('PASS',flush=True)
if __name__=='__main__':main()
