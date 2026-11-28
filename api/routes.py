import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import pickle
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np
from buncek import (
    DetectionConfig,
    ProcessImageConfig,
    SahiConfig,
    UnpackedData,
    YoloConfig,
)
from config import Config
from cool_models import ProcessImageConfigModel, parse_config
from fastapi import Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sort_tracker import Sort
from starlette.background import BackgroundTask

from api import app, fss

MAX_SECONDS = 120          # limit na jedno żądanie, żeby nikt nie wrzucił 2h filmu
MASK_COLOR = (100, 25, 0)
MASK_ALPHA = 0.7

# YOLO + tracker SORT mają stan i nie są thread-safe -> jedno przetwarzanie naraz.
model_lock = threading.Lock()

def blend(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    """Półprzezroczyste nałożenie koloru na piksele z maski (w miejscu)."""
    img[mask] = (
        img[mask].astype(np.float32) * (1 - alpha)
        + np.array(color, np.float32) * alpha
    ).astype(np.uint8)


def new_tracker() -> Sort:
    return Sort(
        max_age=fss.sort_max_age,
        min_hits=fss.sort_min_hits,
        iou_threshold=fss.sort_iou_thr,
    )


# def render_frame(
#     frame: np.ndarray,
#     detections: list[UnpackedData],
#     t: float,
# ) -> np.ndarray:
#     """To samo, co robiła pętla w __main__, tylko zamknięte w funkcji."""
#     img_vis = frame.copy()

#     for det in detections:
#         r_obj = trends.update(det.obj_id, t, det.area_percentage)
#         blend(img_vis, det.mask_np, MASK_COLOR, MASK_ALPHA)

#         x1, y1, x2, y2 = det.bbox
#         fss.draw_bbox(
#             frame=img_vis,
#             x1=x1, y1=y1, x2=x2, y2=y2,
#             text=f"{det.class_name} ({det.conf:.2f}) - {det.area_percentage} - {r_obj.text()}",
#             color=fss.colors[det.class_id],
#             pad=15,
#         )

#     trends.cleanup(t)
#     return img_vis


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# Zwykłe `def` (nie `async def`): FastAPI odpala je w wątku, więc ciężkie
# przetwarzanie nie blokuje całego serwera.
@app.post("/process")
def process_video(
    video: UploadFile = File(..., description="Video file (mp4, avi, mov...)"),
    seconds: float = Form(..., gt=0, le=MAX_SECONDS, description="How many to process [s]"),
    start: float = Form(0.0, ge=0, description="Start from [s]"),
    config: ProcessImageConfigModel = Depends(parse_config)
):
    workdir = Path("C:/Users/table/PycharmProjects/MojeCos2/ogieeen_i_dym/temp_data/fss_")

    workdir.mkdir(parents=True, exist_ok=True)
    process_config = ProcessImageConfig(
        alpha=config.alpha,
        draw=True,
        detection_config=DetectionConfig(
                sahi=SahiConfig(**config.detection_config.sahi.model_dump()),
                yolo=YoloConfig(**config.detection_config.yolo.model_dump()),
            ),
    )
    try:
        suffix = Path(video.filename or "").suffix or ".mp4"
        in_path = workdir / f"input{suffix}"
        with open(in_path, "wb") as f:
            shutil.copyfileobj(video.file, f)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise HTTPException(400, "Nie udało się otworzyć pliku wideo.")

        out_path = workdir / "output.mp4"
        writer = None
        written = 0
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            start_frame = int(start * fps)
            if total > 0 and start_frame >= total:
                raise HTTPException(400, f"start={start}s jest poza filmem (długość ~{total / fps:.1f}s).")
            if start_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            n_frames = max(1, round(seconds * fps))
            with model_lock:
                # Świeży tracker na każdy film, żeby ID/tory z poprzedniego żądania nie przeciekały.
                fss.sort_alg = new_tracker()

                for i in range(n_frames):
                    ok, frame = cap.read()
                    if not ok:
                        break  # film krótszy niż start + seconds -> oddajemy, ile jest

                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                        )

                    draw_img, res_data = fss.proces_images(images=[frame], config=process_config)
                    writer.write(draw_img[0])
                    written += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if written == 0:
            raise HTTPException(400, "Nie odczytano żadnej klatki z filmu.")

        stem = Path(video.filename or "video").stem
        return FileResponse(
            out_path,
            media_type="video/mp4",
            filename=f"{stem}_processed.mp4",
            headers={
                "X-Frames-Processed": str(written),
                "X-Seconds-Processed": f"{written / fps:.2f}",
            },
            # katalog tymczasowy usuwany dopiero PO wysłaniu pliku
            background=BackgroundTask(shutil.rmtree, workdir, ignore_errors=True),
        )
    except Exception:
        shutil.rmtree(workdir, ignore_errors=True)
        raise

