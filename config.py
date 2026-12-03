import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class Config:
    # Overall
    ROOT_PATH: str = Path(__file__).resolve().parent # maybe set static path sar

    # TELEGRAM
    TELEGRAM_API_TOKEN: str = os.getenv("BOT_TOKEN")
    TG_INTERVAL_S: int = 10
    TG_CHAT_ID: int = os.getenv("CHAT_ID")
    

    # Folders
    VIDEOS_FOLDER: Path =  ROOT_PATH / "videos"
    IMAGES_FOLDER: Path =  ROOT_PATH / "images"

    AREAS_FILE: Path = ROOT_PATH / "areas.pkl"

    # SORT
    SORT_MAX_AGE: int = 50
    SORT_MIN_HITS: int = 1
    SORT_IOU_THRESHOLD: float = .3

    # TREND ANALYZER
    TREND_TTL_S: float = 3.0

    # OTHER
    SUMMARY_TTL_S: int = 30
    ALPHA: float = 0.7

    # SAHI MODEL PARAMS
    USE_SAHI: bool = False
    SAHI_CONF_THRESH: float = .2
    SAHI_SLICE_HEIGHT: int = 480
    SAHI_SLICE_WIDTH: int = 480
    SAHI_OVERLAP_HEIGHT_RATIO: float = 0.2
    SAHI_OVERLAP_WIDTH_RATIO: float = 0.2

    # YOLO Model
    YOLO_MODELS_FOLDER_PATH: Path = ROOT_PATH / "models"
    YOLO_MODEL_PATH: Path = YOLO_MODELS_FOLDER_PATH / "s800_cp_del" / "best.pt"
    YOLO_DEVICE: str = "cpu"
    YOLO_IOU: float = .2
    YOLO_CONF_THRESH: float = .2
    YOLO_AUGMENT: bool = True
    YOLO_AGNOSTIC_NMS: bool = True

    # LOGGER
    UVICORN_LOG_CONFIG_PATH: Path = Path(ROOT_PATH) / "api" / "uvicorn_log_config.json"
    CLI_LOG_LEVEL: int = logging.INFO
    FILE_LOG_LEVEL: int = logging.INFO
    LOGS_PATH: Path = ROOT_PATH / "logs" / "logs.log"

    # API
    API_PORT: int = 5000
    API_HOST: str = "http://127.0.0.1"
    API_HOST_NO_PROT: str = "127.0.0.1"
    API_LOG_FILE: str = Path(ROOT_PATH) / "logs" / "api_logs.log"
    API_MODELS_LIST_PATH: Path = Path(ROOT_PATH) / "api" / "model_to_load.json"
    API_MAX_FILE_NUMBER: int = 5
    API_MAX_FILE_BYTES: int = 25 * 1024 * 1024
    API_ALLOWED_EXTENSIONS: tuple[str] = ("image/jpeg", "image/png", "image/tiff", "image/bmp", "image/webp")
    API_MAX_SECONDS: int = 120 # limit per request, so somebody doesn't process 2 hrs o algo
    API_WORKDIR: Path = ROOT_PATH / "temp_data" / "fss_" # folder for temp files (process_video)


    def get_uvicorn_logger(self) -> dict:
        with open(self.UVICORN_LOG_CONFIG_PATH) as f:
            log_config = json.load(f)
            log_config["handlers"]["file_handler"]["filename"] =  Path(self.ROOT_PATH) / "logs" / "api_logs.log"
            return log_config