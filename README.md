# Setup instructions
First of all, install all dependencies from `requirements.txt` (for example, by running `pip install -r requirements.txt`).

Clone the following repositories:
```
git clone https://github.com/vita-group/deblurganv2
git clone https://github.com/megvii-research/nafnet
git clone https://github.com/swz30/Restormer
```

Once the repositories have been cloned, we need to download the corresponding pretrained models.

### DeblurGANv2 Setup
Download `fpn_inception.h5` from [this link](https://drive.google.com/uc?id=1UXcsRVW-6KF23_TNzxw-xC0SzaMfXOaR), and paste it into `deblurganv2/`.

### NAFNet Setup
Download `NAFNet-GoPro-width64.pth` from [here](https://drive.google.com/file/d/1S0PVRbyTakYY9a82kujgZLbMihfNBLfC), and place it inside `nafnet/experiments/pretrained_models/`.

### Restormer Setup
Get `motion_deblurring.pth` from [this link](https://drive.google.com/file/d/1pwcOhDS5Erzk8yfAbu7pXTud606SB4-L), and put it in `Restormer/Motion_Deblurring/pretrained_models/`.

# Run instructions (Milestone 1)
Run the `demo.py` script in the CLI, like so:
```
python .\demo.py [image_path] [-g | -m] [alteration_param] [length]
```

Note that the `image_path` argument is optional. If it's not provided, the application will use a default image instead.

Note that the `-g | -m` represents the type of blur used and is an optional argument.

Note that the `alteration_param` is optional. It represents either the number of kernels used or the angle of motion. `length` is the argument used for the motion length.

# Selective blur / deblur (Milestone 3)
Segments the image into objects (YOLOv8-seg) and applies blur or deblur only on the selected region:
```
python .\segment_demo.py [image_path] [--action deblur|blur|bg-blur] [--model dgan|nafnet|restormer]
                         [--click X Y] [--padding 16] [--feather 0] [--ksize 31] [--out result.png]
```
- Without `--click`, a window opens and you click the object you want to process.
- `bg-blur` keeps all detected objects sharp and blurs the background (bokeh).
- `--padding` is the context (px) added around the object before running the model; `--feather` blends the mask border.
- The YOLO weights (`yolov8n-seg.pt`) are downloaded automatically into `weights/` on first use.

Modules: `segmenter.py` (segmentation, `Segment`, `pick_at`), `roi.py` (crop / paste / feathered alpha), `selective.py` (apply blur or deblur on a region, lazy model loading).

# Disclaimers
The models recommended for use have been pretrained on the GoPro dataset. However, they can be replaced by other models.

### GoPro dataset
You can get the dataset from [here](https://drive.google.com/file/d/1KStHiZn5TNm2mo3OLZLjnRvd0vVFCI0W).