import pickle
import threading
import time
from collections import defaultdict
from collections.abc import Generator
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from config import Config
from custom_decorators import log_call, timeit
from custom_logger import CustomLogger
from sort_tracker import Sort
from trend_analyzer import TrendManager
from yolo_segm import PredictionResult, YoloSegmentation

logger = CustomLogger(
    logger_log_level=Config.CLI_LOG_LEVEL,
    file_handler_log_level=Config.FILE_LOG_LEVEL,
    log_file_name=Config.LOGS_PATH
).create_logger()

###################### DATA OBJECTS ######################
@dataclass
class YoloObjectData:
    bbox: tuple[int, int, int, int]
    class_id: int
    class_name: str
    conf: float
    mask: None | np.ndarray
    polygon: None | np.ndarray

@dataclass
class RestOfData:
    class_name: str
    mask: None | np.ndarray
    polygon: None | np.ndarray

@dataclass
class UnpackedData:
    bbox: tuple[int, int, int, int]
    conf: float
    obj_id: int
    class_id: int
    class_name: str
    polygon: np.ndarray
    mask: np.ndarray
    mask_np: np.ndarray
    area_px: int
    area_percentage: float | None = None

###################### CONFIG ######################
@dataclass
class SahiConfig:
    use_sahi: bool = False
    conf: float = .1
    slice_height: int = 240
    slice_width: int = 240
    overlap_height_ratio: float = 0.3
    overlap_width_ratio: float = 0.3
    match_threshold: float = 0.4

@dataclass
class YoloConfig:
    conf: float = .1
    iou: float = .1

@dataclass
class DetectionConfig:
    sahi: SahiConfig = field(default_factory=SahiConfig)
    yolo: YoloConfig = field(default_factory=YoloConfig)

@dataclass
class ProcessImageConfig:
    alpha: float = 0.5
    draw: bool = False
    detection_config: DetectionConfig = field(default_factory=DetectionConfig)

###################### ----- ######################

@dataclass
class FireSmokeSystem:
    model_path: Path = Config.YOLO_MODEL_PATH
    device: str = Config.YOLO_DEVICE
    sort_max_age: int = Config.SORT_MAX_AGE
    sort_min_hits: int = Config.SORT_MIN_HITS
    sort_iou_thr: float = Config.SORT_IOU_THRESHOLD
    telegram_api_token: str = field(default=Config.TELEGRAM_API_TOKEN, repr=False)

    def __post_init__(self) -> None:
        logger.info("Initializing FireSmokeSystem with: \n" \
                f" - {self.model_path}\n" \
                f" - {self.device}" \
                f" - {self.sort_max_age}" \
                f" - {self.sort_min_hits}" \
                f" - {self.sort_iou_thr}" \
                f" - {self.telegram_api_token[:4]}" \
        )

        logger.info("Initializing yolo module")
        self.yolo_segm = YoloSegmentation(
            model_path=self.model_path,
            device=self.device
        )

        logger.info("Initializing SORT alg")
        self.sort_alg = Sort(
            max_age=self.sort_max_age,
            min_hits=self.sort_min_hits,
            iou_threshold=self.sort_iou_thr
        )

        self.colors = [(100, 125, 200), (200, 50, 125)]

    @timeit(logger=logger, return_val=False)
    def send_tg_message(self, chat_id: int, msg: str):
        def _send():
            try:
                r = requests.post(
                    f"https://api.telegram.org/bot{self.telegram_api_token}/sendMessage",
                    json={"chat_id": chat_id, "text": msg[:4096]},
                    timeout=5,
                )
                if not r.ok:
                    logger.error(f"TG error: HTTP {r.status_code} {r.text[:200]}")
            except requests.RequestException as e:
                logger.error(f"TG error: {type(e).__name__}")
        threading.Thread(target=_send, daemon=True).start()

    def draw_bbox(self,
                frame: np.ndarray,
                x1: int,
                y1: int,
                x2: int,
                y2: int,
                text: str,
                color: tuple[int, int, int],
                rect_th: int = 2,
                font_th: int = 2,
                font_scale: int = 1.4,
                pad: int = 5
            ) -> None:
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, rect_th, 1)
        cv2.putText(frame, text, (x1, y1 + pad), cv2.FONT_HERSHEY_PLAIN, font_scale, color, font_th)
    
    @staticmethod
    def cv2_style(img: np.ndarray) -> dict:
        scale = min(img.shape[:2]) / 1080

        return {
            "font_scale": 3 * scale,
            "text_thickness": max(1, round(4 * scale)),
            "bbox_thickness": max(1, round(6 * scale)),
            "padding": max(1, round(5 * scale)),
        }

    def set_object_ids(self, detections: Generator[YoloObjectData]) -> tuple[np.ndarray, list[RestOfData]]:
        track_data = []
        rest_of_data = []
        for detection in detections:
            class_id = detection.class_id
            class_name = detection.class_name
            x1, y1, x2, y2 = detection.bbox
            conf = detection.conf
            mask = detection.mask
            polygon = detection.polygon

            track_data.append([x1, y1, x2, y2, conf, class_id])
            rest_of_data.append(RestOfData(
                    class_name=class_name,
                    mask=mask,
                    polygon=polygon
                )
            )
        
        updated_tracks = self.sort_alg.update(track_data).astype(float)
        
        return updated_tracks, rest_of_data

    def get_tracking_data(self, sahi_result_raw: PredictionResult, use_sahi: bool, h: int, w: int) -> tuple[np.ndarray, list[RestOfData]]:
        if use_sahi:
            normalized_data = self.yolo_segm.normalize_sahi_results(sahi_result_raw, img_hw=(h, w))
        else:
            normalized_data = self.yolo_segm.normalize_results(sahi_result_raw)
        updated_tracks, rest_of_data = self.set_object_ids(detections=normalized_data)

        return updated_tracks, rest_of_data

    import numpy as np

    @staticmethod
    def zone_check(zones: list[np.array], bbox_center: tuple[int, int]) -> int | None:
        for zone_id, zone in enumerate(zones):
            if cv2.pointPolygonTest(zone, bbox_center, False) > -1:
                return zone_id
        return None

    @staticmethod
    def delete_old_records(summary: dict, ttl_s: int = 30) -> None:
        now = datetime.now()

        for obj_id, data in list(summary.items()):
            if (now - data["last_seen_dt"]).total_seconds() >= ttl_s:
                del summary[obj_id]


    def unpack_this_bs(self, updated_tracks: np.ndarray, rest_of_data: list[RestOfData]) -> Generator:
        for ut in updated_tracks:
            x1, y1, x2, y2, conf, obj_id, class_id, _, det_idx = ut
            if det_idx < 0:
                continue
            rod = rest_of_data[int(det_idx)]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            obj_id, class_id = int(obj_id), int(class_id)
            class_name = self.yolo_segm.model.names[class_id]
            polygon = rod.polygon
            mask = rod.mask
            if mask is None:
                continue
            mask_np = mask.astype(bool)
            area_px = np.count_nonzero(mask_np)

            yield UnpackedData(
                bbox=(x1, y1, x2, y2),
                conf=conf,
                obj_id=obj_id,
                class_id=class_id,
                class_name=class_name,
                polygon=polygon,
                mask=mask,
                mask_np=mask_np,
                area_px=area_px
            )

    @timeit(logger=logger, return_val=True)
    def proces_images(self,
                images: list[np.ndarray],
                config: ProcessImageConfig | None = None) -> tuple[list[np.ndarray], list[UnpackedData]]:

        config = config or ProcessImageConfig()

        alpha = config.alpha
        draw = config.draw
        detection_config_sahi = config.detection_config.sahi
        detection_config_yolo = config.detection_config.yolo

        if detection_config_sahi.use_sahi:
            results, _ = self.yolo_segm.segment_with_sahi(
                images=images,
                conf=detection_config_sahi.conf,
                slice_height=detection_config_sahi.slice_height,
                slice_width=detection_config_sahi.slice_width,
                overlap_height_ratio=detection_config_sahi.overlap_height_ratio,
                overlap_width_ratio=detection_config_sahi.overlap_width_ratio,
                match_threshold=detection_config_sahi.match_threshold,
                plot=False
            )
        else:
            results, _ = self.yolo_segm.segment_with_yolo(
                images=images,
                conf=detection_config_yolo.conf,
                iou=detection_config_yolo.iou,
                plot=False
            )

        res_data = []
        draw_images = []
        for image_id, (img, res) in enumerate(zip(images, results)):
            img_copy = img.copy() if draw else None
            h, w = img.shape[:2]
            img_area = int(h * w)

            updated_tracks, rest_of_data = self.get_tracking_data(
                sahi_result_raw=res,
                use_sahi=detection_config_sahi.use_sahi,
                h=h,
                w=w
            )

            image_data_dict = []

            for row in self.unpack_this_bs(updated_tracks, rest_of_data):
                x1, y1, x2, y2 = row.bbox
                conf = row.conf
                class_id = row.class_id
                class_name = row.class_name
                mask_np = row.mask_np
                area_px = row.area_px
                
                area_percentage = round((area_px / img_area) * 100, 2)
                row.area_percentage = area_percentage

                if draw:
                    img_copy[mask_np] = (
                        img_copy[mask_np].astype(np.float32) * (1 - alpha)
                        + np.array(self.colors[class_id], np.float32) * alpha
                    ).astype(np.uint8)

                    self.draw_bbox(
                        frame=img_copy,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        text=f"{class_name} ({conf:.2f}) - {area_percentage}%",
                        color=self.colors[class_id],
                        pad=+15
                    )

                image_data_dict.append(row)
            res_data.append(image_data_dict)
            draw_images.append(img_copy)

        return draw_images, res_data

    @log_call(logger=logger)
    def proces_video(self,
                     video_path: str | Path,
                     areas_file: str | Path | None = Config.AREAS_FILE,
                     config: ProcessImageConfig | None = None,
                     trends_ttl_s: float = Config.TREND_TTL_S,
                     summary_ttl_s: float = Config.SUMMARY_TTL_S,
                     alpha: float = Config.ALPHA,
                     telegram_chat_id: int = Config.TG_CHAT_ID,
                     telegram_interval_s: int = Config.TG_INTERVAL_S
                    ) -> None:
        config = replace(config or ProcessImageConfig(), draw=False)

        cap = cv2.VideoCapture(video_path)
        if areas_file:
            with open(areas_file, "rb") as f:
                zones = pickle.load(f)
        else:
            zones = []

        trends = TrendManager(ttl_s=trends_ttl_s)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        p_time =time.perf_counter()
        frame_idx = 0

        summary = defaultdict(dict)
        last_tg_global = float("-inf")

        zones = [np.asarray(z, dtype=np.int32) for z in zones]
        zones_centers = []
        for zone in zones:
            M = cv2.moments(zone)
            if M['m00'] != 0:
                zone_cx = int(M['m10'] / M['m00'])
                zone_cy = int(M['m01'] / M['m00'])

                zones_centers.append((zone_cx, zone_cy))

        zones_mask = None
        zone_color = np.array((10, 25, 250), np.float32)

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                logger.warning(f"No frames in {video_path}!!!1111")
                break

            t = frame_idx / fps # for live webcam time.monotonic()
            frame_idx += 1

            img_vis = frame.copy()
            (_, res_data), _ = self.proces_images(images=[frame], config=config)
            res_data = res_data[0]
            if zones:
                if zones_mask is None:  # wykona się tylko przy pierwszej klatce
                    m = np.zeros(frame.shape[:2], np.uint8)
                    for z in zones:
                        cv2.fillPoly(m, [z], 255)
                    zones_mask = m.astype(bool)

                img_vis[zones_mask] = (
                    img_vis[zones_mask].astype(np.float32) * (1 - alpha) + zone_color * alpha
                ).astype(np.uint8)
                cv2.drawContours(img_vis, zones, -1, (255, 255, 255), 2)  # po blendzie, wszystkie strefy

                for zone_id, zc in enumerate(zones_centers):
                    cv2.circle(img_vis, zc, 3, (255, 255, 255), -1)
                    cv2.putText(img_vis, f"AREA {zone_id}", zc, cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)

            for res in res_data:
                x1, y1, x2, y2 = res.bbox
                cx, cy = x1 + (abs(x2 - x1) // 2), y1 + (abs(y2 - y1) // 2)
                conf = res.conf
                class_id = res.class_id
                class_name = res.class_name
                obj_id = res.obj_id
                mask_np = res.mask_np
                area_percentage = res.area_percentage
                zone_id = self.zone_check(zones=zones, bbox_center=(cx, cy))

                r_obj = trends.update(res.obj_id, t, res.area_percentage)

                img_vis[mask_np] = (
                    img_vis[mask_np].astype(np.float32) * (1 - alpha)
                    + np.array(self.colors[class_id], np.float32) * alpha
                ).astype(np.uint8)

                self.draw_bbox(
                    frame=img_vis,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    text=f"{class_name} ({conf:.2f}) - {area_percentage}% - {r_obj.text()}",
                    color=self.colors[class_id],
                    pad=+15
                )

                last_seen_dt = datetime.now()
                summary[obj_id] = {
                    "zone_id": zone_id,
                    "last_seen_dt": last_seen_dt,
                    "last_seen": last_seen_dt.strftime("%d-%m-%Y %H:%M:%S"),
                    "area_percentage": area_percentage,
                    "class_name": class_name,
                    "conf": conf,
                    "text": r_obj.text(),
                }

            self.delete_old_records(summary=summary, ttl_s=summary_ttl_s)
            now = time.monotonic()
            now_dt = datetime.now()

            if now - last_tg_global >= telegram_interval_s:
                lines = [
                    f"{d['class_name']} #{oid} | zone {d['zone_id']} | {d['area_percentage']}% | {d['text']} | Last seen: {(now_dt - d['last_seen_dt']).seconds}s ago"
                    for oid, d in summary.items()
                    if "anal" not in d["text"].lower()
                ]
                if lines:
                    self.send_tg_message(chat_id=telegram_chat_id, msg="\n".join(lines))
                    last_tg_global = now

            trends.cleanup(t)

            c_time = time.perf_counter()
            fps_ = int(1 / (c_time - p_time))
            p_time = c_time

            cv2.putText(img_vis, f"FPS: {fps_}", (10, 25), cv2.FONT_HERSHEY_PLAIN, 1.4, (100, 0, 255), 2)

            cv2.imshow("res", img_vis)
            key = cv2.waitKey(1)
            if key == 27:
                break
        cap.release()
        cv2.destroyAllWindows()
        


if __name__ == "__main__":
    fss = FireSmokeSystem()
    fss.proces_video(
        video_path= Config.VIDEOS_FOLDER / "11584957-hd_1280_720_30fps.mp4"
    )

