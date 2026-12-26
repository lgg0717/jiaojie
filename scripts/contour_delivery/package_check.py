"""Run in the portable bundle. Only verifies files and a forward API on empty arrays."""
from pathlib import Path
import hashlib
import json
import sys


def main():
    root=Path(__file__).resolve().parent
    sys.path.insert(0,str(root))
    index=json.loads((root/"SHA256.json").read_text("utf8"))
    for name,expected in index.items():
        file=(root/name).resolve()
        if not file.is_relative_to(root): raise ValueError("Unexpected file")
        with file.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected: raise ValueError(name)
    from models.contour_runtime import Detector,SHAPES,np,torch,cv2
    torch.set_num_threads(2);cv2.setNumThreads(1)
    print(len(index),"files verified",flush=True)
    for ds in ("neu","gc10"):
        for seed in (42,43,44):
            folder=root/"runs/contour_packages"/f"{ds}_s{seed}_best"
            net=Detector(folder,"cpu")
            if net.ds!=ds or net.meta["seed"]!=seed: raise ValueError(folder)
            image=np.zeros((*SHAPES[ds][0],3),np.uint8)
            rows=net.predict([image],.001)[0]
            if rows.ndim!=2 or rows.shape[1]!=6 or not np.isfinite(rows).all(): raise ValueError("Output mismatch")
            print(folder.name,"CPU OK",flush=True)


if __name__=="__main__": main()
