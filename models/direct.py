"""A single transfer-preserving compression revision, after the six-class NEU degradation.

Keep YOLO11's full pretrained backbone and top-down pathway. Read out three
existing scales, and move the depthwise factorization to P3 regression only.
"""

from collections import OrderedDict

from torch import nn
from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel, yaml_model_load
from ultralytics.utils.torch_utils import initialize_weights

from models.steel import build_detector

DIRECT = ("fpn", "p3dw", "direct")
MATCHED_WIDTH = 0.203125  # Resource-only minimax result in reports/structure_direct.json
DIRECT_LOSSES = {"dspan": "span", "dfree": "free", "dlinear": "linear", "dgrid": "grid", "dside": "side",
                 "dshape": "shape", "dfixed": "fixed", "dadaptive": "adaptive", "dboost": "boost"}


def uniform_detector(classes, width):
    cfg = yaml_model_load("yolo11n.yaml")
    cfg["nc"] = classes
    cfg["scales"]["n"][1] = width
    model = DetectionModel(cfg, verbose=False)
    model.yaml["steel_architecture"] = "r1m"
    return model


def build_direct(name, classes):
    if name not in DIRECT:
        raise ValueError(name)
    model = build_detector("r0", classes)
    head = model.model[-1]
    assert head.i == 23 and head.f == [16, 19, 22]
    if name in ("fpn", "direct"):
        # Last head keeps its state_dict prefix model.23 for matched weight transfer.
        # The graph ends immediately after it, so no removed feature index can be consumed.
        head.f = [16, 13, 10]
        layers = OrderedDict((str(i), block) for i, block in enumerate(model.model) if i < 17)
        layers["23"] = head
        model.model = nn.Sequential(layers)
        model.save = sorted(set(item for item in model.save if item < 17) | set(head.f))
        assert model.model[-1] is head and len(model.model) == 18
    if name in ("p3dw", "direct"):
        branch = head.cv2[0]
        for index in (0, 1):
            original = branch[index].conv
            cin, cout = original.in_channels, original.out_channels
            assert (cin, cout, original.kernel_size, original.stride) == (64, 64, (3, 3), (1, 1))
            replacement = nn.Sequential(Conv(cin, cin, 3, 1, g=cin), Conv(cin, cout, 1))
            initialize_weights(replacement)
            branch[index] = replacement
        head.np = sum(p.numel() for p in head.parameters())
    model.yaml["steel_architecture"] = name
    return model
