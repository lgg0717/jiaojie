"""Provenance links from full-development checkpoints to the numeric deployment archive."""
from scripts.steel_v3.paper_evidence import *
import json,zipfile,hashlib,gzip
def run():
    release=V/'release';ck(release/'manifest_v8.json');meta=read(release/'manifest_v8.json')
    file=release/'steel_v3_gain_inference_v8.zip'
    ck(file,meta['sha256'])
    assert file.stat().st_size==meta['bytes']
    records=[];time=doc(Q/'recorded_during_run.json')
    with zipfile.ZipFile(file) as z:
        members=z.namelist()
        raw=z.read('SHA256.json')
        assert raw.endswith(b'\\n')
        try:json.loads(raw)
        except json.JSONDecodeError as exc:assert exc.msg=='Extra data'
        else:raise AssertionError("Unexpected manifest format")
        index=json.loads(raw[:-2])
        assert len(members)==len(set(members))==len(index)+1 and index==meta['files']
        for p,h in index.items():
            assert hashlib.sha256(z.read(p)).hexdigest()==h,p
        for ds in DATA:
            files=doc(G/ds/'best.json')['files']
            for seed in SEEDS:
                prefix=f'bundles/gain/{ds}_s{seed}/'
                folder=V/f'devices/gain/{ds}_s{seed}'
                cert=doc(folder/'manifest.json')
                assert (cert['dataset'],cert['seed'])==(ds,seed)
                for name in ['manifest.json',*cert['weights']]:
                    h=ck(folder/name,index[prefix+name])
                    if name!='manifest.json':assert cert['weights'][name]==h
                    if ds=='gc10':assert time['files'][relative(folder/name)]==h
                orig={}
                for a in ['student','r0']:
                    which=[p for p in files if (f'flat_s{seed}/best/predictions' in p or f'flat_gc10_recovery_s{seed}/best/predictions' in p)
                           ] if a=='student' else [p for p in files if p.endswith(f'{ds}_r0_s{seed}/validation/predictions.json.gz')]
                    assert len(which)==1
                    with gzip.open(ROOT/which[0],'rt',encoding='utf8') as f:x=json.load(f)
                    assert x['dataset']==ds and x['seed']==seed and x['sha256']==cert['source'][a]
                    orig[a]=dict(record=which[0],weight=x['sha256'],epoch=x.get('epoch'))
                head=D/ds/f'full/s{seed}/gain.npz'
                ck(head,cert['source']['gain']);assert cert['weights']['gain.npz']==sha(head)
                records.append(dict(dataset=ds,seed=seed,weights=cert['weights'],linked=orig,used_external=(ds=='gc10')))
    ck(Path(__file__))
    write(Q/'bundle_audit.json',dict(members=len(members),release_sha256=sha(file),provenance=records,
        manifest_json_valid=False,removed_for_reading='two literal trailing bytes 0x5c 0x6e',files=CACHE))
    print(sha(file),len(members),[(a['dataset'],a['seed'],a['linked']['student']['epoch']) for a in records])
if __name__=='__main__':run()

