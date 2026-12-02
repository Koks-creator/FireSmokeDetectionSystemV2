import base64
from typing import Annotated

import cv2
import numpy as np
from buncek import UnpackedData
from fastapi import Form
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

################################### Input Models ###################################
Prob = Annotated[float, Field(ge=0.0, le=1.0)]
Channel = Annotated[int, Field(ge=0, le=255)]

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class SahiConfigModel(StrictModel):
    use_sahi: bool = False
    conf: Prob = 0.1
    slice_height: int = Field(240, ge=32, le=4096)
    slice_width: int = Field(240, ge=32, le=4096)
    overlap_height_ratio: float = Field(0.3, ge=0.0, lt=1.0)
    overlap_width_ratio: float = Field(0.3, ge=0.0, lt=1.0)
    match_threshold: Prob = 0.4

    @model_validator(mode="after")
    def check_effective_stride(self):
        if self.use_sahi:
            stride_h = self.slice_height * (1 - self.overlap_height_ratio)
            stride_w = self.slice_width * (1 - self.overlap_width_ratio)
            if min(stride_h, stride_w) < 32:
                raise ValueError(
                    "overlap ratios are too high for these slice sizes "
                    f"(effective stride {stride_h:.0f}x{stride_w:.0f} px, min 32)"
                )
        return self

class YoloConfigModel(StrictModel):
    conf: Prob = 0.1
    iou: Prob = 0.1

class DetectionConfigModel(BaseModel):
    sahi: SahiConfigModel = Field(default_factory=SahiConfigModel)
    yolo: YoloConfigModel = Field(default_factory=YoloConfigModel)

class ProcessImageConfigModel(StrictModel):
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    draw: bool = True

    detection_config: DetectionConfigModel = Field(default_factory=DetectionConfigModel)

################################### Response Models ###################################
class DetectionData(StrictModel):
    bbox: tuple[int, int, int, int]
    conf: float
    obj_id: int
    class_id: int
    class_name: str
    area_px: int
    area_percentage: float | None = None

class ImageResponse(BaseModel):
    proc_time: float
    items_len: int
    detections: list[list[DetectionData]]
    draw_imgs: list[str] # bytes

################################### Tools ###################################
def _prefix_loc(errors: list[dict], prefix: tuple) -> list[dict]:
    out = []
    for err in errors:
        err = dict(err)
        err["loc"] = prefix + tuple(err.get("loc", ()))
        out.append(err)
    return out

def parse_config(config: str = Form(default="{}")) -> ProcessImageConfigModel:
    try:
        parsed = ProcessImageConfigModel.model_validate_json(config)
    except ValidationError as e:
        # include_context=False -> ctx bywa nieserializowalne (obiekty wyjątków)
        raise RequestValidationError(
            _prefix_loc(
                e.errors(include_url=False, include_context=False),
                ("body", "config"),
            )
        ) from e

    return parsed

def numpy_to_base64(img_np: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", img_np)

    return base64.b64encode(buf).decode("utf-8")