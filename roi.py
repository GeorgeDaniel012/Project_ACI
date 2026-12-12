"""ROI helpers: crop around a mask (with padding) and paste a processed crop back."""
from typing import Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]  # x1, y1, x2, y2 (x2/y2 exclusive)


def mask_bbox(mask: np.ndarray) -> Optional[Box]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def pad_box(box: Box, padding: int, shape: Tuple[int, int]) -> Box:
    """Grows the box by `padding` px on every side, clipped to the image."""
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    return max(0, x1 - padding), max(0, y1 - padding), min(w, x2 + padding), min(h, y2 + padding)


def crop_roi(image: np.ndarray, mask: np.ndarray, padding: int = 16) -> Tuple[np.ndarray, Box]:
    box = mask_bbox(mask)
    if box is None:
        raise ValueError("Empty mask")
    box = pad_box(box, padding, image.shape)
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2].copy(), box


def hard_alpha(mask: np.ndarray, box: Box) -> np.ndarray:
    """Binary alpha (float 0/1) cropped to the ROI. Swap this for a feathered alpha to blend smoothly."""
    x1, y1, x2, y2 = box
    return mask[y1:y2, x1:x2].astype(np.float32)


def feather_alpha(mask: np.ndarray, box: Box, radius: int) -> np.ndarray:
    """Gaussian-feathered alpha; radius=0 gives the hard mask."""
    alpha = hard_alpha(mask, box)
    if radius <= 0:
        return alpha
    k = 2 * radius + 1
    return np.clip(cv2.GaussianBlur(alpha, (k, k), radius / 2.0), 0.0, 1.0)


def paste_roi(base: np.ndarray, processed: np.ndarray, box: Box, alpha: np.ndarray) -> np.ndarray:
    """Blends `processed` into a copy of `base` inside `box`: out = a * processed + (1 - a) * base."""
    x1, y1, x2, y2 = box
    out = base.copy()
    a = alpha[..., None]
    region = base[y1:y2, x1:x2].astype(np.float32)
    blended = a * processed.astype(np.float32) + (1.0 - a) * region
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(base.dtype)
    return out
