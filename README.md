# Fire Smoke Detection System V2

## Short description
It's the 2nd version of my Fire Smoke Detection system. The new version use YOLO segmentation to calculate what percentage of the frame is occupied by each object, it uses SORT algorithm to set unique id per each object then it analyzes trend of each of them wherever area is shrinking or extending, the last step is sending Telegram message if there are ny detections. There is also an option to prepare zones for webcam/video, so there is a way to assign detected object to zone.

[![video](https://img.youtube.com/vi/yO9u1Fy3P38/0.jpg)](https://www.youtube.com/watch?v=yO9u1Fy3P38)


## Setup
  - Python 3.13+ o algo
  - ```pip install -r requirements.txt```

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

https://huggingface.co/datasets/baizhanquan/FireDetectionDataset-flame-outdoor-small-flame-vn

#### baizhanquan/FireDetectionDataset-flame-outdoor-small-flame-v
It contains 13896 images (12322 train, 733 test, 841 valid), 2 classes smoke (index 0), fire (index 1).

#### Some processing
First of all, both datasets have been combined. There is class index mismatch, in the first dataset smoke has index 1 and in the second it's the opposite, **FireDetectionDataset-flame-outdoor-small-flame-v** is larger so class indexes have been swapped in the **fire-smoke-08het dataset** - see `Swapping class indexes` section in the notebook. In one experiment dataset have been cleaned of duplicated images but only those with less labels.

#### Validation dataset
Validation dataset has been created from 300 images of the core dataset using `make_val` function in the notebook (`Validation dataset` section).


## yolo_segm.py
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

## buncek.py
Core module of the project, just like mentioned in the overview it has the following tasks:
 - detection objects and it's masks (yolo_segm.py)
 - calcualting area percentage (what percentage of the frame is occupied by the object)
 - setting unique ids for each of them (sort_tracker.py)
 - checking in which zone this object sits
 - analyzing trend for each object (trend_analyzer.py)
 - sending Telegram message
