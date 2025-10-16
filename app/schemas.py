from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class Box(BaseModel):
    cls: Literal['diseased']
    conf: float = Field(..., ge=0, le = 1)
    x1: int
    y1: int
    x2: int
    y2: int


class PredictResponse(BaseModel):
    is_diseased: bool
    max_confidence: float
    num_detections: int
    image_width: int
    image_height: int
    threshold_conf: float
    boxes: List[Box]
    annotated_image_base64: Optional[str] = None
    prediction_text: Optional[str] = None
