"""Make a portable archive with the original source and arrays and a strict JSON inventory."""
from scripts.steel_v3.paper_evidence import *
import json,zipfile,hashlib,subprocess,tempfile,os
Z=V/'release/steel_v3_gain_checked.zip'
BASE=V/'release/steel_v3_gain_inference_v8.zip'
def raw(obj):return (json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()
def digest(b):return hashlib.sha256(b).hexdigest()
HOW="""# D3 单图推理与原模型对照

本包保留历史 v8 全部 Python、C++ 和模型数组。用本说明替换过时的开发期文字，重建严格 JSON 文件清单。原清单在右花括号后误加了两个字面字符，旧包保留。无训练、无外部数据适配。文件名中的 checked 表示摘要和离线加载经过核验。

## 使用

在解压根目录运行。路径可以包含中文。请使用新的输出目录。输入为磁盘图像，NEU 的宽×高为 200×200，GC10 为 2048×1000。预测器对尺寸做严格检查。原始 Severstal 长图不适用此单图入口。外部评估另有固定四窗协议。

    python -B -I scripts/steel_v3/predict.py --version gain --dataset neu --model gain --seed 42 --device cpu --image "neu_image.jpg" --out "example_neu"
    python -B -I scripts/steel_v3/predict.py --version gain --dataset gc10 --model gain --seed 42 --device cuda:0 --image "gc10_image.jpg" --out "example_gc"

输出目录包含 detections.json 和 detections.png。坐标按原图 xyxy 给出。阈值默认 0.25。--model 允许 r0、student、gain 和 unified。--seed 可用 42、43、44。保留 --version gain。默认使用原检测画幅与 FP32，不加 --fast 时不要求本机编译 C++。可选快速实现的工具链、显卡和精度会改变数值及耗时，不能把默认命令称为计时结果。包中 bench.py 的完整计时依赖项目独立保存的训练输入，本包不包含数据集。

本机软件环境为 Python 3.11.18、torch 2.7.1+cu128、torchvision 0.22.1+cu128、ultralytics 8.4.192、numpy 2.4.6、opencv-python 5.0.0.93。包内不带解释器和第三方依赖。离线指在已有兼容依赖时不需要下载权重、访问标签或运行教师。未在其他电脑验证。

## 解释

D3 和 S 按两个数据集分别拟合。D3 在两库开发验证中提高细长 AP，参数等价量与估算计算均下降约 26%。同条件端到端时延高于 R0。非焊缝细长仅 23 个框，平均增益的联合区间跨零。外部数据仅用于固定 GC10 权重的二值定位检验。不要把本包用于未经验证的生产验收。请结合本项目 reports/steel_v3/independent 下的完整证据阅读。

SHA256.json 给出除清单自身外每个文件的 SHA256。该清单用于检查文件一致性，校验来源还需对照本项目保存的整包 SHA256。
"""
def build():
    assert sha(BASE)==read(Q/'bundle_audit.json')['release_sha256']
    with zipfile.ZipFile(BASE) as original:
        entries={n:original.read(n) for n in original.namelist() if n not in ('RESULTS.md','SHA256.json')}
    assert len(entries)==75
    known=read(BASE.parent/'manifest_v8.json')['files']
    for n,b in entries.items():
        assert digest(b)==known[n]
        if n.endswith('.py'):compile(b,n,'exec')
    entries['README.md']=HOW.encode()
    entries['SHA256.json']=raw({n:digest(b) for n,b in entries.items()})
    if not Z.exists():
        with zipfile.ZipFile(Z,'x') as z:
            for n,b in sorted(entries.items()):
                entry=zipfile.ZipInfo(n,(2026,12,25,0,0,0))
                z.writestr(entry,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(Z) as z:
        assert z.testzip() is None and z.namelist()==sorted(entries)
        for n in z.namelist():
            assert z.read(n)==entries[n]
            if n.endswith('.json'):json.loads(z.read(n))
    print('archive verified',sha(Z),len(entries),flush=True)
def check(device):
    root=V/'release'/'checks';root.mkdir(exist_ok=True)
    seen=[]
    with tempfile.TemporaryDirectory(dir=root) as td:
        with zipfile.ZipFile(Z) as z:z.extractall(td)
        dir=Path(td)
        env=dict(os.environ,PYTHONUTF8='1',YOLO_CONFIG_DIR=str(dir/'runs/.ultralytics'))
        val=doc(Q/'bundle_audit.json')['provenance']
        for ds in DATA:
            im=next(iter(sorted((ROOT/'data'/ds/'images'/'train').glob('*.jpg'))))
            for seed in SEEDS:
                dest=dir/(ds+str(seed))
                cmd=[sys.executable,'-B','-I','-X','utf8','scripts/steel_v3/predict.py','--version','gain','--dataset',ds,
                     '--model','gain','--seed',str(seed),'--device',device,'--image',str(im),'--out',str(dest)]
                cp=subprocess.run(cmd,cwd=dir,env=env,text=True,encoding='utf8',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                if cp.returncode:raise RuntimeError(cp.stdout[-1800:])
                r=read(dest/'detections.json');png=dest/'detections.png'
                assert r['model']=='gain' and r['seed']==seed and r['dataset']==ds and r['input_sha256']==sha(im)
                assert r['manifest']==sha(V/f'devices/gain/{ds}_s{seed}/manifest.json')
                assert png.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
                assert all(0.25<=q['score']<=1 and np.isfinite(q['xyxy']).all() for q in r['outputs'])
                seen.append(dict(input=relative(im),archive_run=r,png_sha256=sha(png)))
                print(ds,seed,len(r['outputs']),flush=True)
    write(Q/f"portable_{device.split(':')[0]}.json",dict(sha256=sha(Z),size=Z.stat().st_size,files=77,
             identical_to_v8_code_and_weights=75,check=sha(Path(__file__)),isolated=True,device=device,outputs=seen))
if __name__=='__main__':
    build()
    if len(sys.argv)>1:check(sys.argv[1])

