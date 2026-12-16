r"""Comparison: demo.py (whole image) vs. segment_demo.py (segmented area only) on GoPro.

Three experiments, each on N valid random images from the GoPro split (default: 100 from `test`):

  deblur           blurred input -> demo.py deblurs the whole frame with each model,
                   segment_demo.py deblurs all YOLO-detected objects (crops pasted back in the masks).
                   Both outputs are compared with the sharp frame INSIDE the object masks only.
  segment-blur     sharp input -> demo.py blurs the whole frame (gaussian and motion),
                   segment_demo.py blurs all detected objects. Compared inside the object masks.
  background-blur  sharp input -> demo.py blurs the whole frame (gaussian and motion),
                   segment_demo.py blurs the background (everything outside the objects).
                   Compared inside the background mask.

Blur outputs are compared with two references, inside the same area:
  * the sharp original -> how strongly each script blurred the area
  * demo.py's output   -> how closely segment_demo.py reproduces the full-image blur

Images where YOLO finds no objects (or, for background blur, no background) are skipped and
replaced by the next random image, so every experiment ends with N valid images.
segment-blur and background-blur use two different sets of sharp images.

Time: demo.py         = blur / deblur time on the whole frame (model loading excluded)
      segment_demo.py = YOLO segmentation + blur / deblur of the segmented area
PSNR is capped at 100 dB (100 dB = identical pixels).

Outputs (resumable: an interrupted run continues where it stopped):
  <csv-dir>/<experiment>_raw.csv        per image: demo.py, segment_demo.py, difference (segment_demo - demo)
  <csv-dir>/<experiment>_summary.csv    averages
  <csv-dir>/<experiment>_skipped.csv    images that were replaced, with the reason
  <csv-dir>/<experiment>_settings.json  settings used for the run
  <charts-dir>/<experiment>_psnr_ssim.png and <experiment>_speed_vs_quality.png

Examples:
    python evaluation.py
    python evaluation.py --dataset-dir C:\Users\Dumi\Downloads\GOPRO_Large --num-images 100 --seed 42
    python evaluation.py --experiments segment-blur background-blur
    python evaluation.py --charts-only
"""
import argparse
import csv
import json
import random
import sys
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from skimage.metrics import structural_similarity
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from blur import gaussian_blur, motion_blur  # noqa: E402
from roi import mask_bbox, pad_box  # noqa: E402
from segmenter import YoloSegmenter, background_mask, union_mask  # noqa: E402
from selective import (  # noqa: E402
    apply_to_region,
    blur_background,
    deblur_segments,
    gaussian_blur_segments,
    get_adapter,
    motion_blur_segments,
)

# Load order matters (same as benchmark.py): nafnet and Restormer both ship a `basicsr` package.
MODELS = {"dgan": "DeblurGANv2", "nafnet": "NAFNet", "restormer": "Restormer"}
EXPERIMENTS = ("segment-blur", "background-blur", "deblur")
BLURS = ("gaussian", "motion")
DEMO, SEG, DIFF = "demo.py", "segment_demo.py", "difference (segment_demo - demo)"
REF_SHARP, REF_DEMO = "sharp original", "demo.py output"
BASELINE = "Blurred input"
INFO_COLS = ["scene", "filename", "n_objects", "region_coverage_pct", "seg_time_s"]
# (summary column, value format, name, unit, minimum y-span)
METRIC_SPECS = (("Mean_PSNR_dB", "{:.2f} dB", "PSNR", " (dB)", 1.0), ("Mean_SSIM", "{:.4f}", "SSIM", "", 0.01))
COLORS = {BASELINE: "#8c8c8c", "DeblurGANv2": "#3498db", "NAFNet": "#2ecc71", "Restormer": "#9b59b6",
          "gaussian": "#e67e22", "motion": "#e74c3c"}
PSNR_CAP = 100.0
SSIM_MARGIN = 8  # SSIM uses a 7x7 window: with >= 3 px of margin, values inside the mask equal a full-frame SSIM map
IMG_EXT = {".png", ".jpg", ".jpeg"}
DUMMY = np.zeros((256, 256, 3), dtype=np.uint8)

# --------------------------------------------------------------------------- dataset
def resolve_split_dir(dataset_dir: Path, split: str) -> Path:
    """Accepts GOPRO_Large, its parent folder, or the split folder itself."""
    for cand in (dataset_dir / split, dataset_dir / "GOPRO_Large" / split, dataset_dir):
        if cand.is_dir() and any((d / "sharp").is_dir() for d in cand.iterdir() if d.is_dir()):
            return cand
    raise FileNotFoundError(
        f"No GoPro '{split}' split found under {dataset_dir}. Expected <dir>/{split}/<scene>/(blur|sharp)/*.png"
    )

def list_images(split_dir: Path, folder: str):
    out = []
    for scene in sorted(d for d in split_dir.iterdir() if d.is_dir()):
        img_dir = scene / folder
        if img_dir.is_dir():
            out += [(scene.name, f.name, f) for f in sorted(img_dir.iterdir()) if f.suffix.lower() in IMG_EXT]
    return out

def deblur_candidates(split_dir: Path, blur_folder: str, seed: int):
    """(scene, filename, blurred path, sharp path) in a fixed random order."""
    pairs = []
    for scene, name, blur_path in list_images(split_dir, blur_folder):
        sharp_path = split_dir / scene / "sharp" / name
        if sharp_path.exists():
            pairs.append((scene, name, blur_path, sharp_path))
    random.Random(seed).shuffle(pairs)
    return pairs

def blur_candidates(split_dir: Path, seed: int):
    """Two different random sets of sharp images: one for segment blur, one for background blur."""
    sharp = [(scene, name, path, path) for scene, name, path in list_images(split_dir, "sharp")]
    random.Random(seed + 1).shuffle(sharp)
    return {"segment-blur": sharp[0::2], "background-blur": sharp[1::2]}

def read_rgb(path: Path):
    bgr = cv2.imread(str(path))
    # OpenCV reads BGR, the models expect RGB (same as demo.py / segment_demo.py)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# --------------------------------------------------------------------------- metrics
def region_metrics(ref: np.ndarray, img: np.ndarray, mask: np.ndarray):
    """PSNR / SSIM of `img` vs. `ref`, counting only the pixels inside `mask`."""
    x1, y1, x2, y2 = pad_box(mask_bbox(mask), SSIM_MARGIN, ref.shape)
    r, i, m = ref[y1:y2, x1:x2], img[y1:y2, x1:x2], mask[y1:y2, x1:x2]
    mse = ((r[m].astype(np.float64) - i[m].astype(np.float64)) ** 2).mean()
    psnr = PSNR_CAP if mse == 0 else min(PSNR_CAP, 10.0 * np.log10(255.0 ** 2 / mse))
    _, ssim_map = structural_similarity(r, i, channel_axis=2, data_range=255, full=True)
    return float(psnr), float(ssim_map[m].mean())

def same_pixels_pct(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    return float(np.all(a[mask] == b[mask], axis=-1).mean() * 100.0)

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def timed(fn, *args, **kwargs):
    sync()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    sync()
    return out, time.perf_counter() - t0

def odd(k: int) -> int:
    """blur.py turns even kernel sizes into the next odd number."""
    return k + 1 if k % 2 == 0 else k

# --------------------------------------------------------------------------- models / operations
def blur_functions(args):
    """Whole-image blur (demo.py) and selective blur (segment_demo.py) for each blur type."""
    k, length, angle = args.gaussian_ksize, args.motion_length, args.motion_angle
    pad, feather = args.padding, args.feather
    full = {
        "gaussian": lambda img: gaussian_blur(img, ksize=k),
        "motion": lambda img: motion_blur(img, length=length, angle=angle),
    }
    segment = {
        "gaussian": lambda img, segs: gaussian_blur_segments(img, segs, ksize=k, padding=pad, feather=feather),
        "motion": lambda img, segs: motion_blur_segments(img, segs, length=length, angle=angle,
                                                         padding=pad, feather=feather),
    }
    background = {
        "gaussian": lambda img, segs: blur_background(img, segs, ksize=k, feather=feather),
        # segment_demo.py's bg-blur is gaussian only; this is the same call as blur_background with motion blur
        "motion": lambda img, segs: apply_to_region(img, background_mask(segs, img.shape[:2]), full["motion"],
                                                    padding=0, feather=feather),
    }
    return full, {"segment-blur": segment, "background-blur": background}

class MinSizeAdapter:
    """DeblurGANv2 crashes on crops under ~64 px (its FPN shrinks the input 32x and then needs >= 2 px).
    Crops smaller than `min_size` are padded by mirroring their edges, deblurred, and cut back to the original size."""

    def __init__(self, adapter, min_size: int = 128):
        self.adapter = adapter
        self.min_size = min_size

    def deblur(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        pad_h, pad_w = max(0, self.min_size - h), max(0, self.min_size - w)
        if pad_h == 0 and pad_w == 0:
            return self.adapter.deblur(image)
        top, left = pad_h // 2, pad_w // 2
        padded = cv2.copyMakeBorder(image, top, pad_h - top, left, pad_w - left, cv2.BORDER_REFLECT_101)
        return self.adapter.deblur(padded)[top:top + h, left:left + w]


class Runtime:
    """Loads YOLO and the deblur models once, on first use (YOLO first, as frontend.py does)."""

    def __init__(self, args):
        self.args = args
        self._segmenter = None
        self._adapters = None
        self.full_blur, self.selective_blur = blur_functions(args)

    @property
    def segmenter(self):
        if self._segmenter is None:
            print("Loading YOLOv8-seg...")
            self._segmenter = YoloSegmenter(weights=self.args.weights, conf=self.args.conf)
            self._segmenter.segment(DUMMY)  # load + warm up
        return self._segmenter

    def adapters(self):
        if self._adapters is None:
            if not torch.cuda.is_available():
                raise SystemExit("CUDA is not available (the deblur model adapters require a GPU).")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            _ = self.segmenter  # load YOLO before the model repos are put on sys.path
            self._adapters = {}
            for key, name in MODELS.items():
                if key in self.args.models:
                    print(f"Loading {name}...")
                    adapter = get_adapter(key)
                    adapter.deblur(DUMMY)  # warm up so the first timing is fair
                    self._adapters[name] = MinSizeAdapter(adapter)
            sync()
            torch.cuda.empty_cache()
        return self._adapters

# --------------------------------------------------------------------------- experiments
def deblur_fields(model_names):
    cols = INFO_COLS + ["Blurred_PSNR", "Blurred_SSIM"]
    for m in model_names:
        for method in ("demo", "segment_demo", "diff"):
            cols += [f"{m}_{method}_PSNR", f"{m}_{method}_SSIM", f"{m}_{method}_Time_s"]
    return cols

def blur_fields():
    cols = list(INFO_COLS)
    for b in BLURS:
        for method in ("demo", "segment_demo", "diff"):
            cols += [f"{b}_{method}_vs_sharp_PSNR", f"{b}_{method}_vs_sharp_SSIM", f"{b}_{method}_Time_s"]
        cols += [f"{b}_segment_demo_vs_demo_PSNR", f"{b}_segment_demo_vs_demo_SSIM",
                 f"{b}_segment_demo_vs_demo_same_pixels_pct"]
    return cols

def process_deblur(rt: Runtime, blur_rgb: np.ndarray, sharp_rgb: np.ndarray):
    args = rt.args
    segments, seg_t = timed(rt.segmenter.segment, blur_rgb)  # all objects are selected
    if not segments:
        return None, "no objects detected"
    mask = union_mask(segments, blur_rgb.shape[:2])
    row = {"n_objects": len(segments), "region_coverage_pct": float(mask.mean() * 100.0), "seg_time_s": seg_t}
    row["Blurred_PSNR"], row["Blurred_SSIM"] = region_metrics(sharp_rgb, blur_rgb, mask)

    for name, adapter in rt.adapters().items():
        torch.cuda.empty_cache()
        out, t = timed(adapter.deblur, blur_rgb)  # demo.py: whole frame
        res = {"demo": (*region_metrics(sharp_rgb, out, mask), t)}

        torch.cuda.empty_cache()
        out, t = timed(deblur_segments, blur_rgb, segments, adapter,  # segment_demo.py --action deblur
                       padding=args.padding, feather=args.feather)
        res["segment_demo"] = (*region_metrics(sharp_rgb, out, mask), seg_t + t)
        res["diff"] = tuple(s - d for s, d in zip(res["segment_demo"], res["demo"]))

        for method, (p, s, t) in res.items():
            row[f"{name}_{method}_PSNR"], row[f"{name}_{method}_SSIM"], row[f"{name}_{method}_Time_s"] = p, s, t
    return row, None

def process_blur(rt: Runtime, task: str, sharp_rgb: np.ndarray):
    segments, seg_t = timed(rt.segmenter.segment, sharp_rgb)
    if not segments:
        return None, "no objects detected"
    objects = union_mask(segments, sharp_rgb.shape[:2])
    region = objects if task == "segment-blur" else ~objects
    if not region.any():
        return None, "objects cover the whole frame (no background)"
    row = {"n_objects": len(segments), "region_coverage_pct": float(region.mean() * 100.0), "seg_time_s": seg_t}

    for b in BLURS:
        demo_out, t_demo = timed(rt.full_blur[b], sharp_rgb)                       # demo.py
        seg_out, t_seg = timed(rt.selective_blur[task][b], sharp_rgb, segments)   # segment_demo.py
        d = (*region_metrics(sharp_rgb, demo_out, region), t_demo)
        s = (*region_metrics(sharp_rgb, seg_out, region), seg_t + t_seg)
        for method, vals in (("demo", d), ("segment_demo", s), ("diff", tuple(x - y for x, y in zip(s, d)))):
            (row[f"{b}_{method}_vs_sharp_PSNR"], row[f"{b}_{method}_vs_sharp_SSIM"],
             row[f"{b}_{method}_Time_s"]) = vals
        row[f"{b}_segment_demo_vs_demo_PSNR"], row[f"{b}_segment_demo_vs_demo_SSIM"] = \
            region_metrics(demo_out, seg_out, region)
        row[f"{b}_segment_demo_vs_demo_same_pixels_pct"] = same_pixels_pct(demo_out, seg_out, region)
    return row, None

def experiment_settings(name: str, args) -> dict:
    s = {"split": args.split, "seed": args.seed, "weights": args.weights, "conf": args.conf,
         "padding": args.padding, "feather": args.feather}
    if name == "deblur":
        s.update(blur_folder=args.blur_folder, models=[MODELS[k] for k in MODELS if k in args.models])
    else:
        s.update(gaussian_ksize=odd(args.gaussian_ksize), motion_length=odd(args.motion_length),
                 motion_angle=args.motion_angle)
    return json.loads(json.dumps(s))

def run_experiment(name, candidates, target, csv_dir: Path, fieldnames, settings, process, prepare):
    stem = name.replace("-", "_")
    csv_path = csv_dir / f"{stem}_raw.csv"
    skip_path = csv_dir / f"{stem}_skipped.csv"
    settings_path = csv_dir / f"{stem}_settings.json"

    has_rows = csv_path.exists() and csv_path.stat().st_size > 0
    done = set()
    if has_rows:
        existing = pd.read_csv(csv_path)
        old_settings = json.loads(settings_path.read_text()) if settings_path.exists() else None
        if list(existing.columns) != fieldnames or old_settings != settings:
            raise SystemExit(f"{csv_path.name} was made with different settings (see {settings_path.name}). "
                             f"Delete the {stem}_* files in {csv_dir} or use another --csv-dir.")
        done = set(zip(existing["scene"].astype(str), existing["filename"].astype(str)))
    else:
        settings_path.write_text(json.dumps(settings, indent=2))
        if skip_path.exists():
            skip_path.unlink()  # left over from an older run

    has_skips = skip_path.exists() and skip_path.stat().st_size > 0
    skipped = set()
    if has_skips:
        s = pd.read_csv(skip_path)
        skipped = set(zip(s["scene"].astype(str), s["filename"].astype(str)))

    valid = len(done)
    print(f"[{name}] {valid}/{target} valid images already in {csv_path.name}")
    if valid >= target:
        return
    prepare()

    with open(csv_path, "a", newline="", encoding="utf-8") as f_out, \
            open(skip_path, "a", newline="", encoding="utf-8") as f_skip:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        skip_writer = csv.writer(f_skip)
        if not has_rows:
            writer.writeheader()
        if not has_skips:
            skip_writer.writerow(["scene", "filename", "reason"])

        bar = tqdm(total=target, initial=valid, desc=name)
        for scene, filename, input_path, ref_path in candidates:
            if valid >= target:
                break
            if (scene, filename) in done or (scene, filename) in skipped:
                continue
            inp = read_rgb(input_path)
            ref = inp if ref_path == input_path else read_rgb(ref_path)
            row, reason = (None, "unreadable image") if inp is None or ref is None else process(inp, ref)
            if row is None:
                skip_writer.writerow([scene, filename, reason])
                f_skip.flush()
                continue
            writer.writerow({"scene": scene, "filename": filename, **row})
            f_out.flush()
            valid += 1
            bar.update(1)
        bar.close()

    if valid < target:
        print(f"[{name}] only {valid} valid images were available (asked for {target}).")

# --------------------------------------------------------------------------- summaries
def mean_std(series: pd.Series):
    return series.mean(), series.std()

def summarize_deblur(df: pd.DataFrame, models) -> pd.DataFrame:
    rows = []

    def add(model, method, prefix, with_time=True):
        r = {"Model": model, "Method": method}
        r["Mean_PSNR_dB"], r["Std_PSNR_dB"] = mean_std(df[f"{prefix}_PSNR"])
        r["Mean_SSIM"], r["Std_SSIM"] = mean_std(df[f"{prefix}_SSIM"])
        if with_time:
            r["Mean_Time_ms"], r["Std_Time_ms"] = mean_std(df[f"{prefix}_Time_s"] * 1000.0)
        rows.append(r)

    add(BASELINE, "baseline (no deblur)", "Blurred", with_time=False)
    for m in models:
        add(m, DEMO, f"{m}_demo")
        add(m, SEG, f"{m}_segment_demo")
        add(m, DIFF, f"{m}_diff")

    summary = pd.DataFrame(rows)
    summary["FPS"] = [1000.0 / r.Mean_Time_ms if r.Method in (DEMO, SEG) else np.nan for r in summary.itertuples()]
    demo_ms = {m: pick(summary, Model=m, Method=DEMO)["Mean_Time_ms"] for m in models}
    summary["Speedup_vs_demo"] = [demo_ms[r.Model] / r.Mean_Time_ms if r.Method == SEG else np.nan
                                  for r in summary.itertuples()]
    return summary

def summarize_blur(df: pd.DataFrame, labels: dict) -> pd.DataFrame:
    rows = []
    for b in BLURS:
        for method, label in (("demo", DEMO), ("segment_demo", SEG), ("diff", DIFF)):
            r = {"Blur": b, "Settings": labels[b], "Method": label, "Reference": REF_SHARP}
            r["Mean_PSNR_dB"], r["Std_PSNR_dB"] = mean_std(df[f"{b}_{method}_vs_sharp_PSNR"])
            r["Mean_SSIM"], r["Std_SSIM"] = mean_std(df[f"{b}_{method}_vs_sharp_SSIM"])
            r["Mean_Time_ms"], r["Std_Time_ms"] = mean_std(df[f"{b}_{method}_Time_s"] * 1000.0)
            rows.append(r)
        r = {"Blur": b, "Settings": labels[b], "Method": SEG, "Reference": REF_DEMO}
        r["Mean_PSNR_dB"], r["Std_PSNR_dB"] = mean_std(df[f"{b}_segment_demo_vs_demo_PSNR"])
        r["Mean_SSIM"], r["Std_SSIM"] = mean_std(df[f"{b}_segment_demo_vs_demo_SSIM"])
        r["Same_pixels_pct"] = df[f"{b}_segment_demo_vs_demo_same_pixels_pct"].mean()
        rows.append(r)
    return pd.DataFrame(rows)

def pick(summary: pd.DataFrame, **match) -> pd.Series:
    sel = summary
    for col, value in match.items():
        sel = sel[sel[col] == value]
    return sel.iloc[0]

# --------------------------------------------------------------------------- charts
def draw_bars(ax, items, width, fmt, min_span):
    """items: (x, value, color, hatch). Hatched bars = segment_demo.py."""
    values = [v for _, v, _, _ in items if np.isfinite(v)]
    lo, hi = min(values), max(values)
    span = max(hi - lo, min_span)
    ax.set_ylim(max(0.0, lo - 0.8 * span), hi + 0.25 * span)
    for x, v, color, hatch in items:
        ax.bar(x, v, width, color=color, hatch=hatch or None, edgecolor="white", linewidth=0.8,
               alpha=0.7 if hatch else 1.0)
        ax.text(x, v + 0.02 * span, fmt.format(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

def method_legend():
    return [Patch(facecolor="white", edgecolor="black", label=f"{DEMO} (whole image)"),
            Patch(facecolor="white", edgecolor="black", hatch="//", label=f"{SEG} (segmented area)")]

def fmt_ms(ms: float) -> str:
    return f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"

def draw_pair(ax, demo: pd.Series, seg: pd.Series, color: str, name: str):
    x0, y0 = demo["Mean_Time_ms"], demo["Mean_PSNR_dB"]
    x1, y1 = seg["Mean_Time_ms"], seg["Mean_PSNR_dB"]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.6, shrinkA=9, shrinkB=9))
    ax.scatter(x0, y0, s=180, marker="o", color=color, zorder=5)
    ax.scatter(x1, y1, s=220, marker="^", color=color, edgecolors="black", linewidths=0.8, zorder=5)
    for x, y, tag, dy in ((x0, y0, DEMO, 6), (x1, y1, SEG, -26)):
        ax.annotate(f"{name} ({tag}) ({fmt_ms(x)}, {y:.2f} dB)", (x, y), textcoords="offset points",
                    xytext=(11, dy), fontsize=9, fontweight="bold")

def finish_tradeoff(ax, title, ylabel, path):
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color="gray", markersize=10, label=f"{DEMO} (whole image)"),
        Line2D([], [], marker="^", linestyle="", color="gray", markeredgecolor="black", markersize=11,
               label=f"{SEG} (incl. segmentation)"),
    ], loc="best", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Average Time per Image (ms, log scale) — Lower is Faster", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.margins(x=0.3, y=0.2)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(ax.figure)

def plot_deblur_bars(summary, models, subtitle, path):
    base = pick(summary, Model=BASELINE)
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (col, fmt, metric, unit, min_span) in zip(axes, METRIC_SPECS):
        items = [(0.0, base[col], COLORS[BASELINE], "")]
        for i, m in enumerate(models, start=1):
            items.append((i - width / 2, pick(summary, Model=m, Method=DEMO)[col], COLORS[m], ""))
            items.append((i + width / 2, pick(summary, Model=m, Method=SEG)[col], COLORS[m], "//"))
        draw_bars(ax, items, width, fmt, min_span)
        ax.axhline(base[col], color=COLORS[BASELINE], linestyle="--", linewidth=1)
        ax.set_xticks(range(len(models) + 1))
        ax.set_xticklabels(["Blurred input(no deblur)"] + list(models), fontsize=10)
        ax.set_ylabel(f"Average {metric} {unit} — Higher is Better", fontsize=11)
        ax.set_title(f"{metric} inside the object masks", fontsize=12, fontweight="bold")
    legend = [Patch(facecolor=COLORS[BASELINE], label="Blurred input (baseline)")] + method_legend()
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(f"Deblurring: demo.py vs. segment_demo.py — {subtitle}", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=(0, 0.08, 1, 0.95))
    plt.savefig(path, dpi=200)
    plt.close(fig)

def plot_deblur_tradeoff(summary, models, subtitle, path):
    base = pick(summary, Model=BASELINE)["Mean_PSNR_dB"]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(base, color=COLORS[BASELINE], linestyle="--", linewidth=1.2)
    ax.text(0.01, base, f" Blurred input: {base:.2f} dB", transform=ax.get_yaxis_transform(),
            va="bottom", fontsize=9, color="#555555")
    for m in models:
        draw_pair(ax, pick(summary, Model=m, Method=DEMO), pick(summary, Model=m, Method=SEG), COLORS[m], m)
    finish_tradeoff(ax, f"Deblurring: Speed vs. Quality — demo.py vs. segment_demo.py{subtitle}",
                    "Average PSNR inside the object masks (dB) — Higher is Better", path)

def plot_blur_bars(summary, title, region, subtitle, path):
    width = 0.36
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    labels = [pick(summary, Blur=b)["Settings"] for b in BLURS]
    for c, (col, fmt, metric, unit, min_span) in enumerate(METRIC_SPECS):
        ax = axes[0, c]
        items = []
        for i, b in enumerate(BLURS):
            items.append((i - width / 2, pick(summary, Blur=b, Method=DEMO, Reference=REF_SHARP)[col], COLORS[b], ""))
            items.append((i + width / 2, pick(summary, Blur=b, Method=SEG, Reference=REF_SHARP)[col], COLORS[b], "//"))
        draw_bars(ax, items, width, fmt, min_span)
        ax.set_xticks(range(len(BLURS)))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel(f"Average {metric} {unit} — Lower = Stronger Blur", fontsize=10)
        ax.set_title(f"{metric} vs. the sharp original", fontsize=12, fontweight="bold")

        ax = axes[1, c]
        items = [(i, pick(summary, Blur=b, Reference=REF_DEMO)[col], COLORS[b], "//") for i, b in enumerate(BLURS)]
        draw_bars(ax, items, 0.5, fmt, min_span)
        ax.set_xticks(range(len(BLURS)))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel(f"Average {metric} {unit} — Higher = Closer to demo.py", fontsize=10)
        ax.set_title(f"{metric}: segment_demo.py vs. demo.py output", fontsize=12, fontweight="bold")
    fig.legend(handles=method_legend(), loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle(f"{title}: demo.py vs. segment_demo.py — measured inside the {region} {subtitle}",fontsize=10, fontweight="bold")
    plt.tight_layout(rect=(0, 0.05, 1, 0.94))
    plt.savefig(path, dpi=200)
    plt.close(fig)

def plot_blur_tradeoff(summary, title, region, subtitle, path):
    fig, ax = plt.subplots(figsize=(10, 6))
    for b in BLURS:
        draw_pair(ax, pick(summary, Blur=b, Method=DEMO, Reference=REF_SHARP),
                  pick(summary, Blur=b, Method=SEG, Reference=REF_SHARP), COLORS[b], b.capitalize())
    finish_tradeoff(ax, f"{title}: Speed vs. Blur Strength — demo.py vs. segment_demo.py{subtitle}",
                    f"Average PSNR vs. sharp inside the {region} (dB) — Lower = Stronger Blur", path)

# --------------------------------------------------------------------------- reports
def load_experiment(csv_dir: Path, stem: str):
    csv_path = csv_dir / f"{stem}_raw.csv"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        print(f"{csv_path.name} not found or empty, skipping its report.")
        return None, None
    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"{csv_path.name} has no rows yet, skipping its report.")
        return None, None
    settings_path = csv_dir / f"{stem}_settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    return df, settings

def describe(df: pd.DataFrame, csv_dir: Path, stem: str, split: str, area: str):
    skip_path = csv_dir / f"{stem}_skipped.csv"
    n_skipped = len(pd.read_csv(skip_path)) if skip_path.exists() and skip_path.stat().st_size > 0 else 0
    subtitle = f"GoPro {split} set, {len(df)} random images from {df['scene'].nunique()} scenes"
    info = (f"Images skipped and replaced: {n_skipped} | objects/image: {df['n_objects'].mean():.1f} | "
            f"{area}: {df['region_coverage_pct'].mean():.1f}% of the frame | "
            f"YOLO segmentation: {df['seg_time_s'].mean() * 1000:.0f} ms/image")
    return subtitle, info

def print_summary(title, subtitle, info, summary):
    line = "=" * 130
    print(f"{line} {title} — {subtitle} {info} {line}")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep="-"))
    print(line)

def report_deblur(csv_dir: Path, charts_dir: Path, args):
    df, settings = load_experiment(csv_dir, "deblur")
    if df is None:
        return
    models = [m for m in MODELS.values() if f"{m}_demo_PSNR" in df.columns]
    subtitle, info = describe(df, csv_dir, "deblur", settings.get("split", args.split), "object masks")
    summary = summarize_deblur(df, models)
    summary.to_csv(csv_dir / "deblur_summary.csv", index=False)
    plot_deblur_bars(summary, models, subtitle, charts_dir / "deblur_psnr_ssim.png")
    plot_deblur_tradeoff(summary, models, subtitle, charts_dir / "deblur_speed_vs_quality.png")
    print_summary("DEBLUR (inside the object masks)", subtitle, info, summary)

def report_blur(name: str, csv_dir: Path, charts_dir: Path, args):
    stem = name.replace("-", "_")
    df, settings = load_experiment(csv_dir, stem)
    if df is None:
        return
    k = settings.get("gaussian_ksize", odd(args.gaussian_ksize))
    length = settings.get("motion_length", odd(args.motion_length))
    angle = settings.get("motion_angle", args.motion_angle)
    labels = {"gaussian": f"Gaussian (ksize={k})", "motion": f"Motion (length={length}, angle={angle}°)"}
    if name == "segment-blur":
        title, region = "Segment Blur (all objects)", "object masks"
    else:
        title, region = "Background Blur", "background (outside the objects)"
    subtitle, info = describe(df, csv_dir, stem, settings.get("split", args.split), region)
    summary = summarize_blur(df, labels)
    summary.to_csv(csv_dir / f"{stem}_summary.csv", index=False)
    plot_blur_bars(summary, title, region, subtitle, charts_dir / f"{stem}_psnr_ssim.png")
    plot_blur_tradeoff(summary, title, region, subtitle, charts_dir / f"{stem}_speed_vs_quality.png")
    print_summary(f"{title.upper()} (inside the {region})", subtitle, info, summary)

# --------------------------------------------------------------------------- CLI
def parse_args():
    p = argparse.ArgumentParser(description="demo.py vs. segment_demo.py: deblur, segment blur and background blur")
    p.add_argument("--dataset-dir", default=r"C:\Users\Dumi\Downloads\GOPRO_Large",
                   help="GOPRO_Large folder (or its parent, or the split folder itself)")
    p.add_argument("--split", default="test", choices=["test", "train"],
                   help="use 'test': the models were trained on the GoPro train split")
    p.add_argument("--blur-folder", default="blur", choices=["blur", "blur_gamma"],
                   help="blurred inputs for the deblur experiment")
    p.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    p.add_argument("--num-images", type=int, default=100, help="valid images per experiment")
    p.add_argument("--seed", type=int, default=42, help="random seed for picking the images")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--gaussian-ksize", type=int, default=15, help="gaussian kernel size (both scripts)")
    p.add_argument("--motion-length", type=int, default=21, help="motion blur kernel length (both scripts)")
    p.add_argument("--motion-angle", type=int, default=20, help="motion blur angle in degrees (both scripts)")
    # same defaults as segment_demo.py
    p.add_argument("--weights", default="yolov8n-seg.pt", help="YOLOv8-seg weights")
    p.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    p.add_argument("--padding", type=int, default=16, help="context pixels around each object crop")
    p.add_argument("--feather", type=int, default=0, help="mask blend radius (0 = hard mask)")
    p.add_argument("--csv-dir", default="evaluation_outputs/csv", help="folder for the CSV files")
    p.add_argument("--charts-dir", default="evaluation_outputs/charts", help="folder for the charts")
    p.add_argument("--charts-only", action="store_true", help="only rebuild summaries and charts from the CSVs")
    return p.parse_args()

def resolve_out(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p

def main():
    args = parse_args()
    csv_dir, charts_dir = resolve_out(args.csv_dir), resolve_out(args.charts_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    if not args.charts_only:
        split_dir = resolve_split_dir(Path(args.dataset_dir), args.split)
        print(f"Dataset: {split_dir}")
        rt = Runtime(args)
        pools = None
        for name in EXPERIMENTS:
            if name not in args.experiments:
                continue
            if name == "deblur":
                model_names = [MODELS[k] for k in MODELS if k in args.models]
                run_experiment(name, deblur_candidates(split_dir, args.blur_folder, args.seed), args.num_images,
                               csv_dir, deblur_fields(model_names), experiment_settings(name, args),
                               process=lambda inp, ref: process_deblur(rt, inp, ref),
                               prepare=rt.adapters)
            else:
                pools = pools or blur_candidates(split_dir, args.seed)
                run_experiment(name, pools[name], args.num_images, csv_dir, blur_fields(),
                               experiment_settings(name, args),
                               process=lambda inp, ref, task=name: process_blur(rt, task, ref),
                               prepare=lambda: rt.segmenter)

    for name in EXPERIMENTS:
        if name in args.experiments:
            if name == "deblur":
                report_deblur(csv_dir, charts_dir, args)
            else:
                report_blur(name, csv_dir, charts_dir, args)
    print(f"CSVs: {csv_dir} Charts: {charts_dir}")

if __name__ == "__main__":
    main()
