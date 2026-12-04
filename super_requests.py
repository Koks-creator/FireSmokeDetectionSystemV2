"""
{
  "alpha": 0.5,
  "detection_config": {
    "sahi": {
      "use_sahi": false,
      "conf": 0.1,
      "slice_height": 240,
      "slice_width": 240,
      "overlap_height_ratio": 0.3,
      "overlap_width_ratio": 0.3,
      "match_threshold": 0.4
    },
    "yolo": {
      "conf": 0.1,
      "iou": 0.1
    }
  }
}
"""

import base64
import json
from io import BytesIO

import cv2
import numpy as np
import requests
from config import Config

config = {
  "alpha": 0.5,
  "detection_config": {
    "sahi": {
      "use_sahi": False,
      "conf": 0.1,
      "slice_height": 240,
      "slice_width": 240,
      "overlap_height_ratio": 0.3,
      "overlap_width_ratio": 0.3,
      "match_threshold": 0.4
    },
    "yolo": {
      "conf": 0.1,
      "iou": 0.1
    }
  }
}

files = []
paths = [str(Config.IMAGES_FOLDER / "ajoo.png"), str(Config.IMAGES_FOLDER / "photo_2026-11-09_22-03-29.jpg")]
for file_path in paths:
    with open(file_path, "rb") as f:
        file_content = f.read()
    files.append(
        ("files", (file_path, BytesIO(file_content), "image/png"))
    )

resp = requests.post(
    f"{Config.API_HOST}:{Config.API_PORT}/process_images",
    files=files,
    data={"config": json.dumps(config)},
)

for d in resp.json()["draw_imgs"]:
    img_bgr = cv2.imdecode(np.frombuffer(base64.b64decode(d), np.uint8), cv2.IMREAD_COLOR)

    cv2.imshow("res", img_bgr)
    cv2.waitKey(0)


video_path = Config.VIDEOS_FOLDER / "4052131-hd_1280_720_30fps.mp4"
config = {}

print("video request")
with open(video_path, "rb") as f:
    resp = requests.post(
        f"{Config.API_HOST}:{Config.API_PORT}/process_video",
        files={"video": (str(video_path), f, "video/mp4")},
        data={
            "seconds": 1,
            "start": 0,
            "config": json.dumps(config),
        },
        timeout=600,
    )

resp.raise_for_status()

with open("processed.mp4", "wb") as out:
    out.write(resp.content)