"""Factory registry for pluggable detection / ReID / segmentation models."""

from __future__ import annotations

from typing import Any, Dict, List, Type

_DETECTOR_REGISTRY: Dict[str, Type] = {}
_REID_REGISTRY: Dict[str, Type] = {}
_SEGMENTER_REGISTRY: Dict[str, Type] = {}


def _register_detector(name: str):
    def decorator(cls):
        _DETECTOR_REGISTRY[name] = cls
        return cls
    return decorator


def _register_reid(name: str):
    def decorator(cls):
        _REID_REGISTRY[name] = cls
        return cls
    return decorator


def _register_segmenter(name: str):
    def decorator(cls):
        _SEGMENTER_REGISTRY[name] = cls
        return cls
    return decorator


def list_detectors() -> List[str]:
    return sorted(_DETECTOR_REGISTRY.keys())


def list_reid_models() -> List[str]:
    return sorted(_REID_REGISTRY.keys())


def list_segmenters() -> List[str]:
    return sorted(_SEGMENTER_REGISTRY.keys())


def create_detector(name: str, **kwargs: Any):
    if name not in _DETECTOR_REGISTRY:
        raise ValueError(
            f"Unknown detector '{name}'. Available: {list_detectors()}")
    return _DETECTOR_REGISTRY[name](model_name=name, **kwargs)


def create_reid(name: str, **kwargs: Any):
    if name not in _REID_REGISTRY:
        raise ValueError(
            f"Unknown ReID model '{name}'. Available: {list_reid_models()}")
    return _REID_REGISTRY[name](model_name=name, **kwargs)


def create_segmenter(name: str, **kwargs: Any):
    if name not in _SEGMENTER_REGISTRY:
        raise ValueError(
            f"Unknown segmenter '{name}'. Available: {list_segmenters()}")
    return _SEGMENTER_REGISTRY[name](model_name=name, **kwargs)


from models.detectors import gt_detector  # noqa: E402, F401
from models.detectors import yolov8_detector  # noqa: E402, F401
from models.detectors import yolox_detector  # noqa: E402, F401
from models.detectors import rtdetr_detector  # noqa: E402, F401
from models.reid import osnet_reid  # noqa: E402, F401
from models.reid import resnet_reid  # noqa: E402, F401
from models.reid import clip_reid  # noqa: E402, F401
from models.segmentation import yolov8_seg  # noqa: E402, F401
