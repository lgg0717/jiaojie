"""Pack the exact OpenCV long-side resize of GC10 train images into a read-only pixel file."""

from pathlib import Path
import hashlib
import json
import math
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "gc10" / "images" / "train"
DIRECTORY = ROOT / "runs" / "cache"
IMAGE = DIRECTORY / "gc10_train_640.gray"
INDEX = DIRECTORY / "gc10_train_640.json"
SIZE = (1000, 2048)
HW = (313, 640)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack():
    cv2.setNumThreads(1)
    started = time.perf_counter()
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    images = sorted(TRAIN.glob("*.jpg"))
    assert len(images) == 1840 and not any(TRAIN.glob("*.npy"))
    size = tuple(math.ceil(v * 640 / max(SIZE)) for v in SIZE)
    assert size == HW
    paths = []
    temp = IMAGE.with_suffix(".tmp")
    with temp.open("wb") as output:
        for i, path in enumerate(images):
            raw = np.fromfile(path, dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            assert bgr.shape == SIZE + (3,)
            resized = cv2.resize(bgr, HW[::-1], interpolation=cv2.INTER_LINEAR)
            channel = np.ascontiguousarray(resized[:, :, 0])
            recovered = cv2.cvtColor(channel, cv2.COLOR_GRAY2BGR)
            assert np.array_equal(resized, recovered), path
            output.write(channel.tobytes())
            paths.append(dict(name=path.name, offset=i * math.prod(HW),
                              raw=hashlib.sha256(raw).hexdigest(), resized_bgr=hashlib.sha256(resized).hexdigest()))
            if i % 300 == 0:
                print(i, time.perf_counter() - started, flush=True)
    assert temp.stat().st_size == math.prod(HW) * len(paths)
    info = {"images": len(paths), "hw0": SIZE, "hw": HW, "opencv": cv2.__version__,
            "format": "uint8 gray, row major", "sha256": digest(temp), "files": paths}
    temp.replace(IMAGE)
    tmp_index = INDEX.with_suffix(".json.tmp")
    tmp_index.write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp_index.replace(INDEX)
    print(len(paths), info["sha256"], time.perf_counter() - started)


if __name__ == "__main__":
    pack()
