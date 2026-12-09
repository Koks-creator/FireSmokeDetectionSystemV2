# Fire Smoke Detection System V2

## Short description
It's the 2nd version of my Fire Smoke Detection system. The new version use YOLO segmentation to calculate what percentage of the frame is occupied by each object, it uses SORT algorithm to set unique id per each object then it analyzes trend of each of them wherever area is shrinking or extending, the last step is sending Telegram message if there are ny detections. There is also an option to prepare zones for webcam/video, so there is a way to assign detected object to zone.

[![video](https://img.youtube.com/vi/yO9u1Fy3P38/0.jpg)](https://www.youtube.com/watch?v=yO9u1Fy3P38)


## Setup
  - Python 3.13+ o algo
  - ```pip install -r requirements.txt```
  - create .env file using env_template

## Packages
```
numpy==2.4.3
ultralytics==8.4.19
opencv-python==4.11.0.86
sahi==0.11.34
fastapi==0.134.0
flask==3.1.3
numpy==2.4.3
pydantic==2.12.5
requests==2.32.5
uvicorn==0.42.0
```

## Configuration
Sits in **config.py**, it contains the following sections:
 - Overall
 - Folders
 - SAHI MODEL PARAMS
 - YOLO Model
 - LOGGER
 - API
 - Telegram

## YOLO model
For object detection and segmenation I've trained YoloV11 and datasets I found.

### Datasets
The datasets used come from Roboflow and Huggingface.

#### happy4-ew7wn/fire-smoke-08het dataset
It contains 3072 images (1840 train, 263 test, 969 valid) of smoke and fire, 2 classes HUO (fire, index 0) and YAN (smoke, index 1).

#### baizhanquan/FireDetectionDataset-flame-outdoor-small-flame-v
It contains 13896 images (12322 train, 733 test, 841 valid), 2 classes smoke (index 0), fire (index 1).

https://huggingface.co/datasets/baizhanquan/FireDetectionDataset-flame-outdoor-small-flame-vn

#### Some processing
First of all, both datasets have been combined. There is class index mismatch, in the first dataset smoke has index 1 and in the second it's the opposite, **FireDetectionDataset-flame-outdoor-small-flame-v** is larger so class indexes have been swapped in the **fire-smoke-08het dataset** - see `Swapping class indexes` section in the notebook. In one experiment dataset have been cleaned of duplicated images but only those with less labels (`Deleting duplicated images`).

#### Validation dataset
Validation dataset has been created from 300 images of the core dataset using `make_val` function in the notebook (`Validation dataset` section).

### Training

#### Versions
4 Versions have been tested:
 - vanila
 - vanila_ft20 - fine tuned vanila + additional parameters
 - s800_cp - image size set to 800 + additional parameters
 - s800_cp_del - the same as s800_cp but with dataset cleaning mentioned in `Deleting duplicated images`

#### Vanila
EPOCHS = 22
IMGSZ = 640
BATCH_SIZE = 16

```python
model.train(
    data=CONFIG_YAML_FILE,
    imgsz=IMGSZ, epochs=EPOCHS,
    batch=BATCH_SIZE,
    project=PROJECT,
    name=RUN_NAME)
```

#### Vanila_ft20
EPOCHS = 20
IMGSZ = 640
BATCH_SIZE = 16

```python
model = YOLO(f"{PROJECT}/<run_vanilla>/weights/last.pt")
model.train(
    data=CONFIG_YAML_FILE, imgsz=IMGSZ, batch=BATCH_SIZE,
    epochs=EPOCHS,
    optimizer="SGD", lr0=0.005,
    warmup_epochs=0,
    close_mosaic=5,
    hsv_h=0.015, hsv_s=0.6, hsv_v=0.5,
    degrees=5, translate=0.15,
    mixup=0.0,
    project=PROJECT, name="vanilla_ft20",
)
```

#### s800_cp
EPOCHS = 50
IMGSZ = 800
BATCH_SIZE = 16

```python
model.train(
    data=CONFIG_YAML_FILE,
    imgsz=IMGSZ,               # odległy, mały dym to Twój główny realny błąd
    batch=BATCH_SIZE, epochs=EPOCHS, patience=15,

    optimizer="SGD", lr0=0.01, lrf=0.01,
    momentum=0.937, weight_decay=0.0005,
    warmup_epochs=2, cos_lr=True,
    close_mosaic=10,

    hsv_h=0.01, hsv_s=0.6, hsv_v=0.5,
    degrees=5, translate=0.15, scale=0.6,
    fliplr=0.5, flipud=0.0,
    mosaic=1.0, mixup=0.0,
    copy_paste=0.15,

    project=PROJECT, name=RUN_NAME,
)
```

#### s800_cp_del
The same as s800_cp but with cleaning.

#### Metrics
**box loss** - the lower the better - where and how big is the bbox.

**seg loss** - the lower the better - how well the predicted mask matches the object's shape, pixel by pixel.

**cls loss** - the lower the better - object classification.

**dfl loss** - the lower the better - Distribution Focal Loss, how sharply defined the edge is.

**sem loss** - the lower the better - semantic segmentation loss, an auxiliary loss that assigns a class to every pixel of the whole image (not to individual objects). It only helps the model learn during training.

*train/* losses are calculated on the training set, *val/* losses on the validation set. If train losses keep falling while val losses start rising, the model is overfitting.

**(B)** - metrics calculated for bounding boxes (Box).

**(M)** - metrics calculated for segmentation masks (Mask). IoU is based on the overlap of mask pixels instead of box areas, so it's stricter: the shape has to match, not just the frame.

**precision (B/M)** - the larger the better - what fraction of detections (boxes / masks) were correct.

**recall (B/M)** - the larger the better - what fraction of objects were detected (boxes / masks).

**mAP (B/M)** - the larger the better - mean Average Precision, based on *IoU* (Intersection over Union - the area of the intersection divided by the total area. 1.0 indicates perfect coverage, 0 indicates no overlap). *AP* is the area under the Precision-Recall curve. It shows how well the model balances precision and recall at different confidence thresholds:
  - *mAP50* - IoU 0.5
  - *mAP50-95* - average over IoUs from 0.5 to 0.95

**lr/pg0, lr/pg1, lr/pg2** - learning rate for the three parameter groups of the model (pg0 - biases, pg1 - weights, pg2 - BatchNorm weights). They differ only during warmup in the first epochs, then they decrease together according to the scheduler.

#### Results
All numbers come from the `results.csv` files of the runs and are measured on the 300-image validation set. The plots can be regenerated with `plot_results.py`.

**Best epoch of every run** (best epoch = highest mAP50-95(B) + mAP50-95(M)):

| Run | Epochs | imgsz | Best epoch | P(B) | R(B) | mAP50(B) | mAP50-95(B) | P(M) | R(M) | mAP50(M) | mAP50-95(M) | Train time* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 22 | 640 | 22 | 0.654 | 0.552 | 0.603 | 0.377 | 0.583 | 0.470 | 0.492 | 0.259 | ~4.4 h |
| vanilla_ft20 | 22 + 20 | 640 | 19 (41 in total) | 0.681 | 0.600 | 0.651 | 0.420 | 0.592 | 0.536 | 0.539 | 0.295 | ~3.2 h (+4.4 h) |
| **s800_cp** | 50 | 800 | 45 | **0.723** | 0.622 | **0.678** | **0.433** | **0.606** | **0.578** | **0.570** | **0.310** | ~14.2 h |
| s800_cp_del | 50 | 800 | 47 | 0.658 | **0.652** | 0.664 | 0.424 | 0.595 | **0.578** | 0.555 | 0.297 | ~14.0 h |

![mAP comparison](assets/map_comparison.png)
![Best epoch per run](assets/best_metrics.png)

##### Vanilla
- Training was stopped after 22 epochs while it was still improving: the val losses were still trending down and mAP was still rising.
- The learning rate (`lr/pg0`) was still 0.022 at epoch 22, about 75% of its peak (0.029). The slope of the LR curve matches a linear schedule planned for 80 epochs, so the run never reached the low-LR phase or the close_mosaic phase (the last 10 epochs by default), which is where the final gains usually come from.
- Warmup was unstable: when the LR rose to its peak in epochs 2-3, the metrics collapsed (mAP50(B) dropped from 0.360 to 0.126 and val/cls_loss rose from 2.27 to 3.53). The model recovered by epoch 5.

##### Vanilla_ft20
- Fine-tuning from vanilla's `last.pt` with a lower LR (0.005 → 0.0003) gave the biggest single improvement of all the experiments: +4.7 pp mAP50(B), +4.3 pp mAP50-95(B), +4.7 pp mAP50(M) and +3.6 pp mAP50-95(M). Recall(B) went up from 0.552 to 0.600.
- Most of this gain is the LR decay that vanilla never had, so vanilla + ft20 together work like one complete training run.
- In epoch 1, mAP50(B) dropped to 0.550, below vanilla's 0.603. The optimizer state starts from zero and there was no warmup (`warmup_epochs=0`). The model recovered in epoch 2 (0.626).
- The metrics oscillate between epochs (mAP50(B) between 0.55 and 0.64 in epochs 1-15). The best epoch (19) falls in the close_mosaic phase (epochs 16-20).

##### s800_cp
- This is the best run. It is better than vanilla_ft20 on every mAP: +2.7 pp mAP50(B), +1.3 pp mAP50-95(B), +3.1 pp mAP50(M) and +1.5 pp mAP50-95(M). The largest gains are in precision(B) (+4.2 pp) and recall(M) (+4.1 pp).
- The gains in mAP50(M) and recall(M) fit the expectation that a larger input size helps with small, distant smoke. Several settings changed at once, though (imgsz, copy_paste, scale, cosine LR, longer training), so the gain cannot be attributed to the image size alone.
- The run was trained for 50 epochs: the cosine LR reaches its final value `lr0 * lrf` (0.0001) at epoch 50, so the schedule was set up for 50 epochs and the run was not stopped early by `patience=15`.
- From about epoch 37 the metrics plateau: mAP50(B) rises only from 0.661 to its best of 0.678, and val/box_loss stays at about 1.22-1.23. The train losses keep falling, so the gap between train and val loss grows. The val losses do not rise, so there is no overfitting, but the model is close to saturating with this setup.

![Train vs val loss - s800_cp](assets/train_vs_val_s800_cp.png)

- **Mosaic re-enabled after resume:** mosaic was closed at epoch 41 (`close_mosaic=10`). At that point the train losses jumped (box_loss went from 0.98 to 1.17) and the epoch time dropped from about 1050 s to about 775 s. After training was resumed at epoch 45, both went back to mosaic-on levels (box_loss 0.95, about 1020 s per epoch). This means mosaic was turned on again after the resume, so the no-mosaic phase lasted only for epochs 41-44 instead of 41-50. The same happened in s800_cp_del (no mosaic in epochs 41-47, mosaic back after the resume at epoch 48). The val metrics did not suffer, but the last epochs were not trained as configured.

![Epoch time](assets/epoch_time.png)

##### s800_cp_del
- It is slightly worse than s800_cp on every mAP at the best epoch: -1.4 pp mAP50(B), -0.9 pp mAP50-95(B), -1.5 pp mAP50(M) and -1.2 pp mAP50-95(M). Averaged over the last 5 epochs, the differences are smaller: -1.0, -0.5, -1.3 and -0.7 pp.
- Differences of about 1 pp are similar to the epoch-to-epoch fluctuation (for example, s800_cp's mAP50(B) moves between 0.671 and 0.678 in the last 6 epochs). On a 300-image validation set they are not significant. Deduplication did not improve the results, and there is no clear evidence that it hurt them either.
- If some duplicates were split between train and val, the score of the non-deduplicated run may be slightly inflated by this leakage. In that case the s800_cp_del numbers are the more honest estimate.

##### General observations
- **Box vs mask:** mask metrics are clearly lower than box metrics in every run (best run: mAP50-95 0.433 for boxes vs 0.310 for masks). This is expected for fire and smoke. Both have no fixed shape and blurry edges, and their annotations are subjective, so matching a mask pixel by pixel is much harder than matching a box.
- **mAP50 vs mAP50-95:** the large gap (0.678 vs 0.433 for boxes) means the model finds the objects but places their boundaries imprecisely at high IoU thresholds.
- **Recall is lower than precision** in all runs (best run: P(B) 0.723, R(B) 0.622). The main error is missed objects, not false alarms. For fire detection, a missed fire costs more than a false alarm, so a lower confidence threshold may be worth using in deployment.
- **No overfitting:** in every run, the val losses flatten out but never start to rise.

![Validation losses](assets/val_losses.png)
![Learning rate](assets/lr_schedule.png)

## Main files/modules

### yolo_segm.py
This file is the basic module for using yolo-segm. It handles both regular Yolo and SAHI.

The most important methods are:
 - **segment_with_yolo** - basic method for getting detections with it's mask using regular yolo. Protip: don't set plot=True if you don't need that.
 - **segment_with_sahi** - the same as above, but for SAHI.
 - **normalize_results** - method for transforming raw detection data into some more nice.
 - **normalize_sahi_results** - method for transforming raw detection data (but sahi) into some more nice.

### Example
```python
import cv2
from yolo_segm import YoloSegmentation

ys = YoloSegmentation(
    model_path=r"path to model"
)

img = cv2.imread(f"{Config.IMAGES_FOLDER}/img.png")
res, vis = ys.segment_with_yolo(
    images=[img],
    plot=True # cuz i wanna see detection sar
)

cv2.imshow("res", vis[0])
cv2.waitKey(0)
```

### buncek.py
Core module of the project, just like mentioned in the overview it has the following tasks:
 - detection objects and it's masks (yolo_segm.py)
 - calcualting area percentage (what percentage of the frame is occupied by the object)
 - setting unique ids for each of them (sort_tracker.py)
 - checking in which zone this object sits
 - analyzing trend for each object (trend_analyzer.py)
 - sending Telegram message

### sort_tracker.py
Implementation of SORT (Simple Online and Realtime Tracking) algorithm

### trend_analyzer.py
Module for analyzing object's mask trend, if it's getting larger, stable or smaller and at what rate over time.
Instead of comparing averages from two windows of 5 frames each:
  1. Median filter applied to raw measurements (removes mask flickering),
  2. Linear regression of ln(area) against TIME (not frames) over a window of N seconds
     -> relative rate of change in %/s + doubling/halving time,
  3. Slope significance test (t-statistic) to ensure noise does not produce false trends,
  4. Hysteresis + confirmation by several consecutive measurements -> status remains stable.

### space_picker.py
Simple script for creating zones for you webcam/video, later you can use them in `buncek.py`

### custom_logger.py
Logger, yeah.

### custom_decorators.py
Custom decorators for extended logging and making logging easier.

## Api
Cool api for processing both images and videos but without trend analyzer.

### Routes
 - health
 - proces_images
 - process_video

### Run
Run `api\run.py`

### Test requests
In `super_requests.py` there are example of requests for both video and image processing.

