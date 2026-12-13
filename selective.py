"""Selective (region-based) blur / deblur: the glue between segmentation and the models."""
import os
import sys
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from blur import gaussian_blur, motion_blur
from roi import crop_roi, feather_alpha, paste_roi
from segmenter import Segment, background_mask

PROJECT_ROOT = Path(__file__).resolve().parent

ImageFn = Callable[[np.ndarray], np.ndarray]


def apply_to_region(image: np.ndarray, mask: np.ndarray, fn: ImageFn,
                    padding: int = 16, feather: int = 0) -> np.ndarray:
    """Runs `fn` only on the ROI around `mask` and pastes the result back inside the mask.

    Pixels outside the mask keep their original value (with feather > 0 the border is blended).
    """
    crop, box = crop_roi(image, mask, padding)
    processed = fn(crop)
    alpha = feather_alpha(mask, box, feather)
    return paste_roi(image, processed, box, alpha)


def deblur_segment(image: np.ndarray, segment: Segment, adapter, padding: int = 16, feather: int = 0):
    return apply_to_region(image, segment.mask, adapter.deblur, padding, feather)


def deblur_segments(image: np.ndarray, segments: List[Segment], adapter, padding: int = 16, feather: int = 0):
    """Deblurs each selected segment on its own tight ROI."""
    out = image.copy()
    for seg in segments:
        out = deblur_segment(out, seg, adapter, padding=padding, feather=feather)
    return out


def gaussian_blur_segment(image: np.ndarray, segment: Segment, ksize: int = 31, padding: int = 16, feather: int = 0):
    return apply_to_region(image, segment.mask, lambda c: gaussian_blur(c, ksize=ksize), padding, feather)


def motion_blur_segment(image: np.ndarray, segment: Segment, length: int = 25, angle: int = 0, padding: int = 16, feather: int = 0):
    return apply_to_region(image, segment.mask, lambda c: motion_blur(c, length=length, angle=angle), padding, feather)


def gaussian_blur_segments(image: np.ndarray, segments: List[Segment], ksize: int = 31, padding: int = 16, feather: int = 0):
    """Gaussian blurs each selected segment on its own tight ROI."""
    out = image.copy()
    for seg in segments:
        out = gaussian_blur_segment(out, seg, ksize=ksize, padding=padding, feather=feather)
    return out


def motion_blur_segments(image: np.ndarray, segments: List[Segment], length: int = 25, angle: int = 0, padding: int = 16, feather: int = 0):
    out = image.copy()
    for seg in segments:
        out = motion_blur_segment(out, seg, length=length, angle=angle, padding=padding, feather=feather)
    return out


def blur_background(image: np.ndarray, segments: List[Segment], ksize: int = 31, feather: int = 0):
    """Bokeh effect: keeps the detected objects sharp and blurs everything else."""
    bg = background_mask(segments, image.shape[:2])
    if not bg.any():
        return image.copy()
    return apply_to_region(image, bg, lambda c: gaussian_blur(c, ksize=ksize), padding=0, feather=feather)


_ADAPTERS = {}
_ADAPTER_SPECS = {
    "dgan": ("deblurganv2", "deblurgan_adapter", "DeblurGANv2Adapter"),
    "nafnet": ("nafnet", "nafnet_adapter", "NAFNetAdapter"),
    "restormer": ("Restormer", "restormer_adapter", "RestormerAdapter"),
}


def get_adapter(name: str):
    """Loads a deblur model once, on first use. The sub-repos expect to be the cwd while loading."""
    if name not in _ADAPTER_SPECS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(_ADAPTER_SPECS)}")
    if name not in _ADAPTERS:
        folder, module, cls = _ADAPTER_SPECS[name]
        root = PROJECT_ROOT / folder
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.append(str(PROJECT_ROOT))
        sys.path.insert(0, str(root))
        previous = os.getcwd()
        os.chdir(root)
        try:
            adapter_cls = getattr(__import__(module), cls)
            _ADAPTERS[name] = adapter_cls()
        finally:
            os.chdir(previous)
    return _ADAPTERS[name]
