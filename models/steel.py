"""YOLO11n resource controls, preserving the YAML head widths after transfer."""

from collections import Counter

from torch import nn
from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel, yaml_model_load
from ultralytics.utils.torch_utils import initialize_weights


WIDTHS = {"r1p": 0.1875, "r1f": 0.1953125}
EXPANSION = {6: 0.25, 8: 0.25, 13: 0.25, 19: 0.25, 22: 0.40625}
STRIDES = (5, 7, 17, 20)
ARCHITECTURES = ("r0", *WIDTHS, "a", "b", "r2")


def build_detector(architecture, classes):
    if architecture not in ARCHITECTURES:
        raise ValueError(architecture)
    config = yaml_model_load("yolo11n.yaml")
    config["nc"] = classes
    config["scales"]["n"][1] = WIDTHS.get(architecture, 0.25)
    if architecture in {"b", "r2"}:
        layers = config["backbone"] + config["head"]
        for index, expansion in EXPANSION.items():
            assert layers[index][2] == "C3k2"
            layers[index][3] = [*layers[index][3][:2], expansion]
    model = DetectionModel(config, verbose=False)
    if architecture in {"a", "r2"}:
        for index in STRIDES:
            old = model.model[index]
            cin, cout = old.conv.in_channels, old.conv.out_channels
            assert old.conv.stride == (2, 2)
            block = nn.Sequential(Conv(cin, cin, 3, 2, g=cin), Conv(cin, cout, 1))
            initialize_weights(block)
            block.i, block.f, block.type = old.i, old.f, "DepthwiseDownsample"
            block.np = sum(p.numel() for p in block.parameters())
            model.model[index] = block
    model.yaml["steel_architecture"] = architecture
    assert model.stride.tolist() == [8.0, 16.0, 32.0]
    head_width = {"r1p": 48, "r1f": 56}.get(architecture, 64)
    assert all(branch[-1].in_channels == head_width for branch in model.model[-1].cv3)
    return model


def transfer_matching(model, source):
    """Ultralytics .load() can change the classifier width. Only copy equal tensors."""
    original = source.float().state_dict()
    current = model.state_dict()
    matches = {k: v for k, v in original.items() if k in current and v.shape == current[k].shape}
    incompatible = model.load_state_dict(matches, strict=False)
    assert not incompatible.unexpected_keys
    parameters = dict(model.named_parameters())
    layers = Counter()
    for key, tensor in parameters.items():
        if key in matches:
            layers[int(key.split(".")[1])] += tensor.numel()
    return {
        "loaded_tensors": len(matches),
        "total_tensors": len(current),
        "loaded_parameters": sum(layers.values()),
        "parameters": sum(p.numel() for p in parameters.values()),
        "loaded_by_layer": dict(sorted(layers.items())),
        "initialized": list(incompatible.missing_keys),
    }
