"""Full NEU train-only perturbation audit. Independent finite-dimensional verification."""
from pathlib import Path
import sys,hashlib,json,csv,io
import numpy as np
import cv2
from scipy.fft import rfft2,irfft2
from models.aperture.space import frame,basis,reference,project
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/"reports/aperture"
IMAGE=ROOT/"data/neu/images/train"
LABEL=ROOT/"data/neu/labels/train"
LOCK=REPORT/"pilot_lock.json"
MODES=("keep","swap","free")
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
serial=lambda x:(json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n").encode("utf8")
def save(f,data,mode):
    if mode=="preview":return
    if mode=="verify" or f.exists():assert f.read_bytes()==data,f
    else:
        with f.open("xb") as out:out.write(data)

def direct(d,a,b):
    n=len(d)
    rows=[np.ones((1,n*n)),np.kron(np.eye(n),a.T),np.kron(b.T,np.eye(n))]
    mat=np.vstack(rows)
    v=d.ravel()
    residual=v-mat.T@np.linalg.lstsq(mat.T,v,rcond=1.e-12)[0]
    return residual.reshape(d.shape)

def unit():
    rng=np.random.default_rng(20261222)
    n=9
    err=[]
    for k in range(24):
        boxes=np.array([[4,3,6,1],[3,4,1,8],[4,3,6,1],[5,8,8,1],[6,5,1,7.]])[:k%6]
        if k%2:boxes=boxes[:,[1,0,3,2]]
        h,v=frame(boxes,n)
        x,y=basis(h),basis(v)
        d=rng.normal(size=(n,n))
        ans=project(d,x,y)
        err.append(float(abs(ans-direct(d,h,v)).max()))
        np.testing.assert_allclose(ans,project(ans,x,y),rtol=0,atol=1.e-12)
        assert abs((ans*(d-ans)).sum())<1e-10
    assert max(err)<1e-10
    return dict(cases=len(err),max_error=max(err))

def label(f):return LABEL/(f.stem+".txt")
def listing(images):
    files=[REPORT/"训练图预设.md",REPORT/"投影原理.md",ROOT/"models/aperture/space.py",Path(__file__),ROOT/"configs/neu.yaml"]
    files+=images+[label(p)for p in images]
    return {p.relative_to(ROOT).as_posix():sha(p)for p in files}
def pixels(f):
    p=cv2.imread(str(f),cv2.IMREAD_COLOR)
    assert p is not None and p.shape==(200,200,3)
    return cv2.resize(p,(640,640),interpolation=cv2.INTER_LINEAR).mean(2)
def read(f):
    box=np.fromstring(label(f).read_text("utf-8-sig"),sep=" ").reshape(-1,5)
    _,keep=np.unique(box.astype(np.float32),axis=0,return_index=True)
    if len(box)!=len(keep):box=box[keep]
    wh=box[:,3:]*200
    return box[wh.max(1)>=4*wh.min(1)]
def proposal(a,b):
    u,v=rfft2(a),rfft2(b)
    mag=abs(u)
    g=np.divide(u,mag,out=np.zeros_like(u),where=mag>1.e-10)
    spec=.5*(abs(v)-mag)*g
    spec[0,0]=0
    return irfft2(spec,s=a.shape)

def profile(changes,row):
    cls,x,y,w,h=row
    x,y,w,h=np.array([x,y,w,h])*640.
    if w>h:
        c=changes.transpose(0,2,1)
        mid,along,size,length=y,x,h,w
    else:c,mid,along,size,length=changes,x,y,w,h
    bins=np.arange(640)+.5
    mask=(bins>=along-length*.5)&(bins<along+length*.5)
    assert mask.any()
    # c shape = (arm, longitudinal pixel, transverse pixel).
    p=c[:,mask,:].mean(1)
    q=bins-mid
    region=(q>=-size)&(q<size)
    error=np.sqrt((p[:,region]**2).mean(1))
    center=(q>=-size*.5)&(q<size*.5)
    left=(q>=-1.5*size)&(q<-.5*size)
    right=(q>=.5*size)&(q<1.5*size)
    band=[None]*3
    if mid>=size and 640.-mid>=size and left.any() and right.any() and center.any():
        band=abs(p[:,center].mean(1)-.5*(p[:,left].mean(1)+p[:,right].mean(1))).tolist()
    return error.tolist(),band

def csvout(rows):
    f=io.StringIO()
    c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    c.writeheader()
    c.writerows(rows)
    return f.getvalue().encode("utf-8-sig")

def run(action):
    assert action in ("lock","preview","write","verify")
    cv2.setNumThreads(1)
    paths=sorted(IMAGE.glob("*.jpg"))
    assert len(paths)==1296
    if action=="lock":
        assert not LOCK.exists()
        save(LOCK,serial(dict(files=listing(paths),unit=unit())),"write")
        print(sha(LOCK));return
    lock=json.loads(LOCK.read_bytes())
    assert lock['files']==listing(paths) and max(lock['unit']['max_error'],unit()['max_error'])<1.e-10
    order=np.random.default_rng(20261222).permutation(len(paths))
    donation=dict(zip(order,np.roll(order,-1)))
    image_rows=[];target_rows=[]
    for j,p in enumerate(paths):
        objects=read(p)
        if len(objects)==0:continue
        donor=paths[donation[j]]
        source=pixels(p)
        d=proposal(source,pixels(donor))
        box=objects[:,1:]*640
        # Select at native resolution even for threshold equalities in decimal labels.
        dims=box[:,2:];long=dims.max(1);short=dims.min(1)
        for i in np.where(long<4*short)[0]:
            assert abs(long[i]-4*short[i])<1.e-9
            dims[i,dims[i].argmax()]=4*short[i]
        a,b=frame(box,640)
        assert len(objects)==a.shape[1]+b.shape[1]
        changes,r=reference(d,basis(a),basis(b))
        residual=max(abs(changes[0]@a).max(initial=0.),abs(b.T@changes[0]).max(initial=0.))
        new=source[None,:,:]+changes
        clipped=np.clip(new,0,255)-source
        record=dict(source=p.name,donor=donor.name,objects=len(objects),raw_rms=r[2],kept_rms=min(r),
              retained=float((min(r)/r[2])**2),max_profile=residual,max_mean=float(abs(changes.mean((1,2))).max()),
              rms_gap=float(np.ptp(np.sqrt((changes**2).mean((1,2))))))
        for k,mode in enumerate(MODES):
            record[mode+"_clipped"]=float(((new[k]<0)|(new[k]>255)).mean())
            record[mode+"_rms"]=float(np.sqrt((clipped[k]**2).mean()))
        image_rows.append(record)
        for i,obj in enumerate(objects):
            er,band=profile(clipped,obj)
            row=dict(source=p.name,index_in_group=i+1,cls=int(obj[0]))
            for k,mode in enumerate(MODES):
                row[mode+"_profile"]=er[k];row[mode+"_band"]=band[k]
            target_rows.append(row)
        if len(image_rows)%100==0:print("train only",len(image_rows),len(target_rows),flush=True)
    assert len(target_rows)==559 and len(image_rows)==367,(len(image_rows),len(target_rows))
    groups={};passed=True
    for name,cls in (("全部",None),("夹杂",2),("划痕",5)):
        rows=[r for r in target_rows if cls is None or r["cls"]==cls]
        g=dict(total=len(rows))
        for key in ("profile","band"):
            valid=[r for r in rows if r["keep_"+key] is not None]
            g[key]=[float(np.mean([r[m+"_"+key]for r in valid]))for m in MODES]
            g[key+"_n"]=len(valid)
            if name=="全部" or key=="profile":passed=passed and g[key][0]<min(g[key][1:])
        groups[name]=g
    full=lambda k:np.array([r[k] for r in image_rows])
    errors={k:float(full(k).max()) for k in ("max_profile","max_mean","rms_gap")}
    retain=float(full("retained").mean());rms=float(np.median(full("kept_rms")))
    clipping=[float(full(m+"_clipped").mean())for m in MODES]
    ok=passed and max(errors.values())<.002 and retain>=.5 and rms>=2. and clipping[0]<.01
    info=dict(lock=sha(LOCK),unit=lock["unit"],frames=len(image_rows),targets=len(target_rows),errors=errors,retain=retain,
              median_rms=rms,clipping=clipping,groups=groups,proceed=bool(ok))
    print(info,flush=True)
    fm=lambda xs:" / ".join("%.4f"%x for x in xs)
    txt=["# 横截面保护对真实训练图的影响","","[检查预设](训练图预设.md) · [原理](投影原理.md) · [逐图](frames.csv) · [逐框](objects.csv) · [复算程序](../../scripts/aperture/pilot.py)","",
         "仅用 NEU 的 1,296 张原始训练图，其中 %d 张含 %d 个细长标注。keep、swap、free 依次为保护正确方向、转置约束、只保均值。扰动的灰度单位为 8 位像素值。"%(len(image_rows),len(target_rows)),"",
         f"小矩阵最小二乘检验 {lock['unit']['cases']} 例，最大差 {lock['unit']['max_error']:.2e}。真实图裁剪前，保护读数误差最大 {errors['max_profile']:.2e}，均值误差 {errors['max_mean']:.2e}，三个干预的均方根差至多 {errors['rms_gap']:.2e}。共同扰动均方根中位数 {rms:.3f}，平均保留原扰动能量 {100*retain:.2f}%。三组饱和像素占比均值 {fm(np.array(clipping)*100)}%。","",
         "不加窗的纵向均值剖面误差越小越好。每格按 keep / swap / free 列出。框内外项只在两侧各可读至少半个短边时统计。","",
         "|范围|框|不加窗的剖面误差|两侧可读框|框内外变化差|","|---|---:|---:|---:|---:|"]
    for name,g in groups.items():txt.append(f'|{name}|{g["total"]}|{fm(g["profile"])}|{g["band_n"]}|{fm(g["band"])}|')
    txt+=["","满足全部筛查条件，值得检验训练效果。" if ok else "未满足全部筛查条件，停止此项。","",
          "约束保护加窗平均，不能固定整条缺陷的每个像素。未加窗均值与加窗均值仍相关。这里未测检测成绩，不能推断推理精度、跨库效果或纹理真实性。"]
    for name,value in (("frames.csv",csvout(image_rows)),("objects.csv",csvout(target_rows)),
                       ("pilot.json",serial(info)),("训练图结果.md",("\n".join(txt)+"\n").encode())):save(REPORT/name,value,action)

if __name__=="__main__":run(sys.argv[1])
