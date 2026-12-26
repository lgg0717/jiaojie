"""Drop only repeat JPEG decode/resize. Keep native Ultralytics FIFO and transforms unchanged."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import ultralytics
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import colorstr

from scripts.pack_gc10 import ROOT, HW, IMAGE, INDEX, SIZE, TRAIN, digest

CHECKS = ROOT / "reports" / "gc10_cache_checks.json"


def index_metadata(check_source):
    meta = json.loads(INDEX.read_text("utf-8"))
    assert tuple(meta["hw"]) == HW and tuple(meta["hw0"]) == SIZE and meta["opencv"] == cv2.__version__
    assert meta["images"] == 1840 == len(meta["files"])
    assert digest(IMAGE) == meta["sha256"]
    assert not any(TRAIN.glob("*.npy"))
    if check_source:
        for item in meta["files"]:
            if digest(TRAIN / item["name"]) != item["raw"]:
                raise RuntimeError(f"GC10 source changed {item['name']}")
    return meta


class CachedTrain(YOLODataset):
    pixels = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["pixels"] = None  # Windows workers open independent read-only views of a shared file
        return state

    def load_image(self, i, rect_mode=True, resize_short=False):
        if not rect_mode or resize_short:
            raise ValueError("The read-only GC10 cache only supports normal long-side resizing")
        if self.ims[i] is not None:
            return self.ims[i], self.im_hw0[i], self.im_hw[i]
        if self.pixels is None:
            self.pixels = np.memmap(IMAGE, mode="r", dtype=np.uint8, shape=(len(self), *HW))
        im = cv2.cvtColor(self.pixels[i], cv2.COLOR_GRAY2BGR)
        self.ims[i], self.im_hw0[i], self.im_hw[i] = im, SIZE, HW
        self.buffer.append(i)
        if 1 < len(self.buffer) >= self.max_buffer_length:
            j = self.buffer.pop(0)
            self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
        return im, SIZE, HW


def create(cfg, img_path, batch, data, validating=False):
    assert ultralytics.__version__ == "8.4.192"
    assert Path(img_path).resolve() == TRAIN and cfg.imgsz == 640 and cfg.task == "detect"
    assert not cfg.rect and not cfg.cache and cfg.fraction == 1 and batch == 16
    meta = index_metadata(check_source=True)
    if not validating:
        checks = json.loads(CHECKS.read_text("utf-8"))
        assert checks["index_sha256"] == digest(INDEX) and checks["loader_sha256"] == digest(Path(__file__))
        assert checks["augmentation_matches"] >= 192 and checks["reconstructed"] == 1840
    result = CachedTrain(img_path=img_path, imgsz=cfg.imgsz, batch_size=batch, augment=True,
                         hyp=cfg, rect=False, cache=None, single_cls=cfg.single_cls or False, stride=32,
                         pad=0.0, prefix=colorstr("train: "), task=cfg.task, classes=cfg.classes, data=data,
                         fraction=1.0)
    assert result.augment and not result.cache and result.channels == 3
    assert [Path(path).name for path in result.im_files] == [d["name"] for d in meta["files"]]
    return result


def check_pixels():
    meta = index_metadata(check_source=True)
    packed = np.memmap(IMAGE, mode="r", dtype=np.uint8, shape=(meta["images"], *HW))
    for i, d in enumerate(meta["files"]):
        pixels = cv2.cvtColor(packed[i], cv2.COLOR_GRAY2BGR)
        assert hashlib.sha256(pixels).hexdigest() == d["resized_bgr"]
    return len(packed)
