"""Automatic object segmentation (YOLOv8-seg) used to pick regions for blur / deblur.

Only *where* the objects are matters here (masks + boxes), not what they are.
The `Segment` dataclass is the contract shared with the GUI / feathering / evaluation code.
"""
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}"


@dataclass
class Segment:
    id: int
    mask: np.ndarray                    # (H, W) bool, same resolution as the input image
    bbox: Tuple[int, int, int, int]     # (x1, y1, x2, y2), x2/y2 exclusive
    score: float
    label: str = ""                     # informative only, never required
    area: int = 0

    def contains(self, x: int, y: int) -> bool:
        h, w = self.mask.shape
        return 0 <= y < h and 0 <= x < w and bool(self.mask[y, x])


class YoloSegmenter:
    """Thin wrapper over ultralytics YOLOv8-seg. The model is loaded lazily."""

    def __init__(self, weights: str = "yolov8n-seg.pt", conf: float = 0.25,
                 device: Optional[str] = None, imgsz: int = 640):
        self.weights = weights
        self.conf = conf
        self.device = device
        self.imgsz = imgsz
        self._model = None

    def _resolve_weights(self) -> str:
        path = Path(self.weights)
        if path.exists():
            return str(path)
        WEIGHTS_DIR.mkdir(exist_ok=True)
        local = WEIGHTS_DIR / path.name
        if not local.exists():
            print(f"Downloading {path.name} -> {local}")
            urllib.request.urlretrieve(WEIGHTS_URL.format(name=path.name), local)
        return str(local)

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self._resolve_weights())
        return self._model

    def segment(self, image_rgb: np.ndarray) -> List[Segment]:
        """Returns segments sorted by decreasing area (large first)."""
        model = self._load()
        h, w = image_rgb.shape[:2]
        # ultralytics treats numpy arrays as BGR (OpenCV convention)
        result = model.predict(
            image_rgb[:, :, ::-1], conf=self.conf, imgsz=self.imgsz,
            device=self.device, retina_masks=True, verbose=False,
        )[0]
        if result.masks is None:
            return []

        masks = result.masks.data.cpu().numpy() > 0.5
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        segments = []
        for mask, box, score, cls in zip(masks, boxes, scores, classes):
            if mask.shape != (h, w):  # safety net if retina masks are unavailable
                import cv2
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            area = int(mask.sum())
            if area == 0:
                continue
            ys, xs = np.where(mask)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            segments.append(Segment(0, mask, bbox, float(score), model.names.get(int(cls), str(cls)), area))

        segments.sort(key=lambda s: s.area, reverse=True)
        for i, s in enumerate(segments):
            s.id = i
        return segments


def pick_at(segments: List[Segment], x: int, y: int, score_ratio: float = 0.5) -> Optional[Segment]:
    """Segment under the point (x, y).

    On overlaps the smallest one wins (the top-most object), but only among the confident hits:
    candidates scoring below `score_ratio` * best score are ignored, so a sloppy low-confidence
    mask cannot override a clear detection.
    """
    hits = [s for s in segments if s.contains(x, y)]
    if not hits:
        return None
    best = max(s.score for s in hits)
    confident = [s for s in hits if s.score >= score_ratio * best]
    return min(confident, key=lambda s: s.area)


def union_mask(segments: List[Segment], shape: Tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    for s in segments:
        out |= s.mask
    return out


def background_mask(segments: List[Segment], shape: Tuple[int, int]) -> np.ndarray:
    """Everything that is not covered by any detected object."""
    return ~union_mask(segments, shape)
