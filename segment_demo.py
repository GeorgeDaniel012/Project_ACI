"""Interactive demo: segment an image, click an object, apply blur / deblur only on it.

Examples:
    python segment_demo.py images/000144_19.png                      # click an object, deblur it (NAFNet)
    python segment_demo.py images/000144_19.png --action blur        # blur the clicked object
    python segment_demo.py images/000144_19.png --action bg-blur     # keep objects sharp, blur the background
    python segment_demo.py images/000144_19.png --click 400 300 --no-show --out result.png
"""
import argparse
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from segmenter import YoloSegmenter, pick_at
from selective import blur_background, gaussian_blur_segments, motion_blur_segments, deblur_segments, get_adapter


def overlay(image, segments):
    out = image.copy()
    rng = np.random.default_rng(1)
    for s in segments:
        color = rng.integers(60, 255, 3)
        out[s.mask] = (0.5 * out[s.mask] + 0.5 * color).astype(np.uint8)
    return out


def draw_labels(ax, segments):
    for s in segments:
        x1, y1, _, _ = s.bbox
        ax.text(x1, max(y1 - 4, 8), f"#{s.id} {s.label} {s.score:.2f}", color="white", fontsize=8,
                bbox=dict(facecolor="black", alpha=0.6, pad=1, edgecolor="none"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", nargs="?", default="images/000144_19.png")
    p.add_argument("--action", choices=["deblur", "motion-blur", "gaussian-blur", "bg-blur"], default="deblur")
    p.add_argument("--model", choices=["dgan", "nafnet", "restormer"], default="nafnet")
    p.add_argument("--click", nargs=2, type=int, action="append", metavar=("X", "Y"),
                   help="skip interactive click; repeat to select multiple objects")
    p.add_argument("--multi", action="store_true",
                   help="interactive multi-select: left-click objects, then press Enter")
    p.add_argument("--padding", type=int, default=16, help="context pixels around the object ROI")
    p.add_argument("--feather", type=int, default=0, help="blend radius at the mask border (0 = hard)")
    p.add_argument("--ksize", type=int, default=31, help="gaussian kernel for blur actions")
    p.add_argument("--length", type=int, default=25, help="motion length for blur actions")
    p.add_argument("--angle", type=int, default=25, help="angle for motion blur actions")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--weights", default="yolov8n-seg.pt")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--out", help="save the before/after figure here")
    args = p.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(args.image)
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    segmenter = YoloSegmenter(weights=args.weights, conf=args.conf)
    t0 = time.perf_counter()
    segments = segmenter.segment(image)
    print(f"Segmentation: {len(segments)} objects in {(time.perf_counter() - t0) * 1000:.0f} ms")
    for s in segments:
        print(f"  #{s.id} {s.label:<12} score={s.score:.2f} area={s.area} bbox={s.bbox}")
    if not segments:
        print("No objects found.")
        return

    targets = []
    need_selection = args.action != "bg-blur" or args.multi or bool(args.click)
    if need_selection:
        if args.click:
            pts = args.click
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(overlay(image, segments))
            draw_labels(ax, segments)
            if args.multi:
                ax.set_title("Left-click objects to select, then press Enter")
                pts = plt.ginput(n=-1, timeout=0)
            else:
                ax.set_title("Click an object")
                pts = plt.ginput(1, timeout=0)
            plt.close(fig)
            if not pts:
                return

        seen_ids = set()
        for px, py in pts:
            x, y = int(px), int(py)
            seg = pick_at(segments, x, y)
            if seg is None:
                print(f"No object at ({x}, {y}).")
            elif seg.id not in seen_ids:
                seen_ids.add(seg.id)
                targets.append(seg)

        if not targets:
            print("No objects selected.")
            return
        print("Selected:", ", ".join(f"#{s.id} {s.label}" for s in targets))

    t0 = time.perf_counter()
    if args.action == "bg-blur":
        keep = targets if targets else segments
        result = blur_background(image, keep, ksize=args.ksize, feather=args.feather)
    elif args.action == "gaussian-blur":
        result = gaussian_blur_segments(image, targets, ksize=args.ksize, padding=args.padding, feather=args.feather)
    elif args.action == "motion-blur":
        result = motion_blur_segments(image, targets, length=args.length, angle=args.angle, padding=args.padding, feather=args.feather)
    else:
        adapter = get_adapter(args.model)
        t0 = time.perf_counter()
        result = deblur_segments(image, targets, adapter, padding=args.padding, feather=args.feather)
    print(f"{args.action} done in {(time.perf_counter() - t0) * 1000:.0f} ms")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].imshow(image); axes[0].set_title("Original")
    axes[1].imshow(overlay(image, targets if targets else segments)); axes[1].set_title("Selection")
    axes[2].imshow(result); axes[2].set_title(f"Result ({args.action})")
    for a in axes:
        a.axis("off")
    plt.tight_layout()
    if args.out:
        plt.savefig(args.out, dpi=150)
        print("Saved", args.out)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
