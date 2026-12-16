# Setup instructions
First of all, install all dependencies from `requirements.txt` (for example, by running `pip install -r requirements.txt`).

Clone the following repositories:
```
git clone https://github.com/vita-group/deblurganv2
git clone https://github.com/megvii-research/nafnet
git clone https://github.com/swz30/Restormer
```

## Automatic setup

If you want to setup the rest of the project manually skip this section.

Run the prerequisite setup script with `python .\prereq.py`.

## Manual setup

Once the repositories have been cloned, we need to download the corresponding pretrained models.

### DeblurGANv2 Setup
Download `fpn_inception.h5` from [this link](https://drive.google.com/uc?id=1UXcsRVW-6KF23_TNzxw-xC0SzaMfXOaR), and paste it into `deblurganv2/`.

### NAFNet Setup
Download `NAFNet-GoPro-width64.pth` from [here](https://drive.google.com/file/d/1S0PVRbyTakYY9a82kujgZLbMihfNBLfC), and place it inside `nafnet/experiments/pretrained_models/`.

### Restormer Setup
Download the model from [this Google Drive link](https://drive.google.com/file/d/1sjWskkRE1l7PW1GLdZphDu-SA5v9n9fA/), and put it in `Restormer/Motion_Deblurring/pretrained_models/`.

# Milestone 1 — Project Proposal & Documentation
Problem definition, objectives, proposed architecture, and visual examples:
- [ACI - Milestone 1.pdf](docs/ACI%20-%20Milestone%201.pdf)
- [ACI - Milestone 1.docx](docs/ACI%20-%20Milestone%201.docx)

# Milestone 2 — Models Demo, Synthetic Blur & Benchmarking
Presentation and baseline evaluation report:
- [ACI - Milestone 2.pptx](docs/ACI%20-%20Milestone%202.pptx)
- [Benchmark Report (GoPro Test Set)](benchmark_outputs/BENCHMARK_REPORT.md)

### Run instructions (`demo.py`)
Run the `demo.py` script in the CLI, like so:
```powershell
python .\demo.py [image_path] [-g | -m] [alteration_param] [length]
```

Note that the `image_path` argument is optional. If it's not provided, the application will use a default image instead.

Note that the `-g | -m` represents the type of blur used and is an optional argument (`-g` for Gaussian blur, `-m` for motion blur).

Note that the `alteration_param` is optional. It represents either the kernel size (Gaussian) or the angle of motion (Motion). `length` is the argument used for the motion length.

### Run benchmark (`benchmark.py`)
```powershell
python .\benchmark.py --step 20
```

# Milestone 3 — Selective Blur / Deblur & Object Segmentation

Documentation and results:
- [ACI - Milestone 3.pptx](docs/ACI%20-%20Milestone%203.pptx)
- [Evaluation results: CSVs and charts](evaluation_outputs/) (`evaluation.py`, see section 4)
- [Segmentation demo outputs](segmentation_outputs/)

Automatically segments an image into objects using **YOLOv8-seg** (`ultralytics`) and applies **deblur** or **blur** selectively only on the chosen object (ROI) or on the background (bokeh), leaving the rest of the image untouched.

> **Setup note:** Make sure dependencies are up to date (`pip install -r requirements.txt`, which includes `ultralytics`). The YOLOv8 segmentation weights (`yolov8n-seg.pt`) are downloaded automatically into `weights/` on the first run.

---

## 1. Quick Start — Interactive Demo (`segment_demo.py`)

When run without `--click`, a window opens showing all detected objects colored with semi-transparent masks and numbered labels (`#0 bus`, `#1 person`, etc.). **Click on any object** to process only that region; a second window then displays **Original | Selection | Result**.

### Command Template
```powershell
python .\segment_demo.py [image_path] [--action deblur | gaussian-blur | motion-blur | bg-blur] [--model dgan | nafnet | restormer] [--multi] [--click X Y] [--padding 16] [--feather 0] [--ksize 31] [--conf 0.25] [--weights yolov8n-seg.pt] [--out output_path] [--no-show]
```

### Common Commands
```powershell
# 1. Interactive Selective Deblur (click the object you want to sharpen)
python .\segment_demo.py images/bus_motion_blur.png --action deblur --model nafnet --feather 6

# 2. Interactive Selective Blur (click the object you want to blur)
python .\segment_demo.py images/bus.jpg --action gaussian-blur --ksize 41 --feather 8
python .\segment_demo.py images/bus.jpg --action motion-blur --length 40 --angle 185 --feather 6

# 3. Multi-object Selective Deblur / Blur (left-click multiple objects, then press Enter)
python .\segment_demo.py images/bus_motion_blur.png --action deblur --model nafnet --multi --feather 6
python .\segment_demo.py images/bus.jpg --action gaussian-blur --multi --ksize 41 --feather 8

# 4. Automatic Background Blur / Bokeh (keeps all detected objects sharp, or add --multi to pick which objects stay sharp)
python .\segment_demo.py images/bus.jpg --action bg-blur --ksize 41 --feather 8
python .\segment_demo.py images/bus.jpg --action bg-blur --multi --ksize 41 --feather 8

# 5. Choose a different deblur model (dgan = fastest, nafnet = balanced, restormer = highest quality)
python .\segment_demo.py images/bus_motion_blur.png --action deblur --model dgan --feather 6
python .\segment_demo.py images/bus_motion_blur.png --action deblur --model restormer --feather 6

# 6. Headless / Scripted run (single or multiple --click flags, save output directly)
python .\segment_demo.py images/bus_motion_blur.png --action deblur --model nafnet --click 150 600 --click 280 600 --padding 16 --feather 6 --no-show --out segmentation_outputs/05_multi_select_deblur.png
```

### All CLI Arguments
| Argument | Default | Description |
| :--- | :--- | :--- |
| `image` | `images/000144_19.png` | Path to input image (positional, optional). |
| `--action` | `deblur` | Operation to apply: `deblur` (sharpen selected object(s)), `gaussian-blur` (gaussian blur selected object(s)), `motion-blur` (motion blur selected object(s)), or `bg-blur` (blur everything outside detected/selected objects). |
| `--model` | `nafnet` | Deblur model used when `--action deblur`: `dgan` (DeblurGANv2), `nafnet` (NAFNet), or `restormer` (Restormer). |
| `--multi` | `False` | Interactive multi-select mode: left-click as many objects as you want, then press **Enter** to process all of them. |
| `--click X Y` | *(interactive)* | Pixel coordinates `(x, y)` to select an object without opening the click window. Can be repeated (e.g. `--click 150 600 --click 280 600`). |
| `--padding` | `16` | Context margin (in pixels) added around the object's bounding box before running inference (useful for ablation tests: `0`, `16`, `32`). |
| `--feather` | `0` | Gaussian feathering radius (in pixels) at the mask boundary (`0` = hard mask, e.g. `6`–`8` = smooth transition). |
| `--ksize` | `31` | Gaussian blur kernel size for `--action gaussian-blur` and `--action bg-blur`. |
| `--length` | `25` | Motion blur length (in pixels) for `--action motion-blur`. |
| `--angle` | `25` | Motion blur angle (in degrees) for `--action motion-blur`. |
| `--conf` | `0.25` | Minimum YOLO confidence threshold (`0.0`–`1.0`). |
| `--weights` | `yolov8n-seg.pt` | YOLO segmentation weights file (auto-downloaded to `weights/` if missing; e.g. `yolov8s-seg.pt` for higher accuracy). |
| `--out` | *(none)* | Save the 3-panel comparison figure (`Original | Selection | Result`) to this path. |
| `--no-show` | `False` | Do not open the Matplotlib result window (useful for batch runs). |

Example outputs generated on `images/bus.jpg` and `images/bus_motion_blur.png` are stored in `segmentation_outputs/`.

---

## 2. Architecture & Python API (for GUI, Blending & Evaluation)

The pipeline is split into three decoupled modules so the GUI, mask-blending (feathering), and evaluation scripts can plug in directly:

- **`segmenter.py`** — Runs YOLOv8-seg (`YoloSegmenter`) and returns a list of `Segment` objects (`id`, `mask` `(H, W) bool`, `bbox` `(x1, y1, x2, y2)`, `score`, `label`, `area`). Also provides `pick_at(segments, x, y)`, `union_mask(segments, shape)`, and `background_mask(segments, shape)`.
- **`roi.py`** — ROI cropping and pasting helpers: `crop_roi(image, mask, padding)`, `hard_alpha(mask, box)`, `feather_alpha(mask, box, radius)`, and `paste_roi(base, processed, box, alpha)`.
- **`selective.py`** — Connects segmentation to blur/deblur models with lazy model loading (`get_adapter("dgan" | "nafnet" | "restormer")`), plus `deblur_segment(s)`, `gaussian_blur_segment(s)`, `motion_blur_segment(s)` (the plural versions take a list of segments), `blur_background`, and the generic `apply_to_region(image, mask, fn, padding, feather)`.

### Minimal Integration Example
```python
import cv2
from segmenter import YoloSegmenter, pick_at
from selective import (
    deblur_segment, deblur_segments,
    gaussian_blur_segment, motion_blur_segment,
    blur_background, get_adapter,
)

image_rgb = cv2.cvtColor(cv2.imread("images/bus_motion_blur.png"), cv2.COLOR_BGR2RGB)

# 1. Segment image once (returns List[Segment] sorted by area)
segmenter = YoloSegmenter()
segments = segmenter.segment(image_rgb)

# 2. Pick object at a click position (x, y)
target = pick_at(segments, x=150, y=600)

# 3. Apply selective deblur (loads model lazily once and caches it)
if target is not None:
    adapter = get_adapter("nafnet")  # "dgan" | "nafnet" | "restormer"
    deblurred = deblur_segment(image_rgb, target, adapter, padding=16, feather=6)

# Or blur a single object (gaussian / motion) / blur the background (bokeh)
blurred_obj = gaussian_blur_segment(image_rgb, target, ksize=41, padding=16, feather=8)
motion_obj = motion_blur_segment(image_rgb, target, length=40, angle=185, padding=16, feather=6)
bokeh = blur_background(image_rgb, segments, ksize=41, feather=8)

# Several objects at once
all_deblurred = deblur_segments(image_rgb, segments, adapter, padding=16, feather=6)
```

---

## 3. Desktop Application (`frontend.py`)

Tkinter GUI built on top of the same segmentation / ROI pipeline:
```powershell
python .\frontend.py
```
1. **Upload image** and then **Segment image** (YOLO runs once and the detected objects are drawn on the left canvas).
2. **Click an object** on the left canvas to select it (tick **Multi-select** to select or deselect several objects).
3. Pick the **Action** (`deblur`, `gaussian-blur`, `motion-blur`, `bg-blur`) and, for `deblur`, the **Model** (`dgan`, `nafnet`, `restormer`).
4. Tune **Padding**, **Feather**, **Blur kernel** (gaussian), **Blur length** and **Blur angle** (motion) and press **Process**. The result appears on the right canvas.
5. **Save result** exports the processed image.

---

## 4. Experimental Evaluation (`evaluation.py`)

Compares `demo.py` (the model runs on the whole image) with `segment_demo.py` (the model runs only on the segmented objects) on GoPro, with three experiments: `deblur`, `segment-blur` and `background-blur`. The metrics (PSNR / SSIM) are computed only inside the processed region (object masks or background), and the time of `segment_demo.py` includes the YOLO segmentation.

```powershell
# defaults: GoPro test split, 100 random valid images per experiment, seed 42
python .\evaluation.py --dataset-dir <path_to_gopro_dataset>

# only some experiments / models
python .\evaluation.py --dataset-dir <path_to_gopro_dataset> --experiments deblur --models nafnet restormer

# rebuild summaries and charts from existing CSVs (no model is run)
python .\evaluation.py --charts-only
```

> **Dataset path note:** Replace `<path_to_gopro_dataset>` with the local folder where you downloaded/extracted the GoPro dataset (e.g. `D:\GOPRO\GOPRO_3840FPS_AVG_3-21` or `C:\Users\<user>\Downloads\GOPRO_Large`). Both `benchmark.py` and `evaluation.py` accept `--dataset-dir`.

Main options: `--dataset-dir`, `--split test|train`, `--experiments`, `--models`, `--num-images`, `--seed`, `--padding`, `--feather`, `--gaussian-ksize`, `--motion-length`, `--motion-angle`, `--weights`, `--conf`, `--csv-dir`, `--charts-dir`. The run is resumable: an interrupted run continues from the existing CSVs.

Outputs (`evaluation_outputs/`):
- `csv/<experiment>_raw.csv`, `_summary.csv`, `_skipped.csv` (images without detections, replaced by the next random image) and `_settings.json`
- `charts/<experiment>_psnr_ssim.png` and `<experiment>_speed_vs_quality.png`

Deblurring results (100 images, metrics inside the object masks):

| Model | PSNR full image | PSNR segmented (ROI) | Time full image | Time segmented (incl. YOLO) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DeblurGANv2 | 28.74 dB | 25.53 dB | 255 ms | 406 ms | 0.63x |
| NAFNet | 33.40 dB | 31.50 dB | 1395 ms | 732 ms | 1.91x |
| Restormer | 32.39 dB | 32.43 dB | 23457 ms | 2122 ms | 11.05x |

The blurred input has 24.55 dB PSNR on the same images. Running the heavy models only on the objects is a big win for Restormer and NAFNet, while DeblurGANv2 is faster and better on the whole image. For the blur experiments, the segmented background blur reproduces the full-image blur on the background almost exactly (100 dB PSNR).

---

# Disclaimers
The models recommended for use have been pretrained on the GoPro dataset. However, they can be replaced by other models.

### GoPro dataset
You can get the dataset from [here](https://drive.google.com/file/d/1KStHiZn5TNm2mo3OLZLjnRvd0vVFCI0W).