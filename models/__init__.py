"""Model registry for detection, ReID, and segmentation backends."""

from models.registry import (
    create_detector,
    create_reid,
    create_segmenter,
    list_detectors,
    list_reid_models,
    list_segmenters,
)

__all__ = [
    "create_detector",
    "create_reid",
    "create_segmenter",
    "list_detectors",
    "list_reid_models",
    "list_segmenters",
]
