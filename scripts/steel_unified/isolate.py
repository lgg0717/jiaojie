"""Isolated release smoke test. Pattern images are synthetic and are not used as accuracy evidence."""
from pathlib import Path
import hashlib,json,sys,os
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
os.environ["YOLO_CONFIG_DIR"]=str(ROOT/"runs/.ultralytics")
if __name__=="__main__":
    for key,digest in json.loads((ROOT/"SHA256.json").read_text("utf8")).items():
        p=(ROOT/key).resolve()
        assert p.is_relative_to(ROOT) and hashlib.sha256(p.read_bytes()).hexdigest()==digest
    from scripts.steel_unified.infer import model,torch,cv2,np,R
    assert Path(R.__file__).resolve().is_relative_to(ROOT)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    fast="--fast" in sys.argv
    for d in ("neu","gc10"):
        h,w=R.V.SHAPES[d][0]
        x=np.random.default_rng(4312).integers(20,180,size=(h,w),dtype=np.uint8)
        x[h//3,h//6:w*2//3]=238
        im=cv2.cvtColor(x,cv2.COLOR_GRAY2BGR)
        for s in (42,43,44):
            m=model(d,s,fast)
            y=m.predict(im,.001)
            assert y.dtype==np.float32 and y.shape[1]==6 and len(y)<=300 and np.isfinite(y).all()
            assert (y[:,2:4]>y[:,:2]).all() and (np.diff(y[:,4])<=0).all()
            np.testing.assert_array_equal(y,m.predict(im,.001))
            print(json.dumps(dict(ds=d,seed=s,device=str(m.device),rows=len(y),sha256=hashlib.sha256(y.tobytes()).hexdigest())),flush=True)
            del m
