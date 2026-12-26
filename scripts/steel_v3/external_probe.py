from __future__ import annotations
import io, requests, zipfile, json
from pathlib import Path

URL = "https://huggingface.co/datasets/rohanath/severstal-steel-detection/resolve/main/Severstal%20Steel%20Defect%20Detection.zip?download=true"
SIZE = 2568669047

class RemoteReader(io.RawIOBase):
    def __init__(self, url=URL, size=SIZE, chunk=4_000_000):
        self.url, self.size, self.chunk = url, size, chunk
        self.pos, self.cache = 0, {}
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        if whence == 0: p = offset
        elif whence == 1: p = self.pos + offset
        elif whence == 2: p = self.size + offset
        else: raise ValueError(whence)
        if p < 0: raise ValueError(p)
        self.pos = p
        return p
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0: return b""
        start, end, out = self.pos, self.pos + n, bytearray()
        cur = start
        while cur < end:
            block = (cur // self.chunk) * self.chunk
            stop = min(self.size, block + self.chunk)
            if block not in self.cache:
                r = requests.get(self.url, headers={"Range": f"bytes={block}-{stop-1}"}, timeout=180)
                r.raise_for_status()
                if r.status_code != 206: raise RuntimeError((r.status_code, r.headers.get("content-range")))
                self.cache[block] = r.content
            data = self.cache[block]
            lo, hi = cur - block, min(len(data), end - block)
            out.extend(data[lo:hi])
            cur = block + hi
        self.pos = end
        return bytes(out)

def main():
    z = zipfile.ZipFile(RemoteReader())
    names = z.namelist()
    print(json.dumps({
        "entries": len(names),
        "train_images": sum("/train/" in n and n.lower().endswith(".jpg") for n in names),
        "val_images": sum("/val/" in n and n.lower().endswith(".jpg") for n in names),
        "test_images": sum("/test_images/" in n and n.lower().endswith(".jpg") for n in names),
        "csv": [n for n in names if n.lower().endswith(".csv")],
        "yaml": [n for n in names if n.lower().endswith((".yaml", ".yml"))],
        "train_examples": [n for n in names if "/train/" in n and n.lower().endswith(".jpg")][:3],
        "val_examples": [n for n in names if "/val/" in n and n.lower().endswith(".jpg")][:3],
    }, ensure_ascii=False, indent=2))
    val = [n for n in names if "/val/images/" in n and not "/._" in n and n.lower().endswith(".jpg")]
    print("clean_val", len(val), val[:5])
    csv_name = "severstal-steel-defect-detection/train.csv"
    rows = z.read(csv_name).decode("utf8").splitlines()
    csv_ids = {line.split(",", 1)[0].strip() for line in rows[1:] if "," in line}
    print("csv_rows", len(rows)-1, "val_csv_match", sum(Path(n).name in csv_ids for n in val))
    print("val_dims", end=" ")
    import cv2, numpy as np
    im = cv2.imdecode(np.frombuffer(z.read(val[0]), np.uint8), cv2.IMREAD_COLOR)
    print(tuple(int(x) for x in im.shape))
    print("val_nonimages", [n for n in names if "/val/" in n and "/._" not in n and not n.lower().endswith(".jpg")][:10])
    labs = [n for n in names if "/val/labels/" in n and "/._" not in n and n.lower().endswith(".txt")]
    nonempty = next((n for n in labs if z.read(n)), labs[0])
    print("val_labels", len(labs), "example", repr(z.read(nonempty).decode("utf8", "replace")))
    tlabs = [n for n in names if "/train/labels/" in n and "/._" not in n and n.lower().endswith(".txt")]
    tnon = next((n for n in tlabs if z.read(n)), tlabs[0])
    print("train_labels", len(tlabs), "example", repr(z.read(tnon).decode("utf8", "replace")))
    for n in [x for x in names if x.lower().endswith(("dataset.yaml", "train.csv"))]:
        b = z.read(n)
        print(n, len(b), repr(b[:500].decode("utf8", "replace")))

if __name__ == "__main__": main()
