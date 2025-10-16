import base64
from io import BytesIO
from typing import List, Tuple


import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

try:
    from torch.serialization import add_safe_globals
    # Lớp của Ultralytics
    from ultralytics.nn.tasks import (
        DetectionModel, SegmentationModel, ClassificationModel
    )
    from ultralytics.nn.modules import (
        Conv, C2f, Bottleneck, SPPF, Concat, Detect, Segment, DFL
    )
    add_safe_globals([
        DetectionModel, SegmentationModel, ClassificationModel,
        Conv, C2f, Bottleneck, SPPF, Concat, Detect, Segment, DFL
    ])

    import torch.nn as nn
    add_safe_globals([
        nn.Sequential,
        nn.Module,  
        nn.Conv2d, nn.ConvTranspose2d,
        nn.BatchNorm2d, nn.SyncBatchNorm,
        nn.ReLU, nn.LeakyReLU, nn.SiLU, nn.Sigmoid, nn.Hardswish,
        nn.MaxPool2d, nn.AvgPool2d,
        nn.Upsample, nn.Identity, nn.Dropout, nn.Flatten,
        nn.Linear
    ])
except Exception as e:
    print("[SAFE_GLOBALS] skip:", e)

# 2) Ép torch.load mặc định weights_only=False 

_real_torch_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _real_torch_load(*args, **kwargs)
torch.load = _patched_load

class YoloDiseaseModel:

    def __init__(self, weights_path: str):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(weights_path)

        if self.model.names.get(0, "diseased") != "diseased":
             print("[WARN] Class name at index 0 is not 'diseased'. Current names:", self.model.names)
    
    def _pil_to_np_bgr(self, pil_img: Image.Image) -> np.ndarray:
        rgb = np.array(pil_img.convert("RGB"))
        return rgb[:, :, ::-1]
    
    def predict(
        self,
        pil_img: Image.Image,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        imgsz: int = 640,
        min_area: int = 0,
    ):
        np_bgr = self._pil_to_np_bgr(pil_img)
        h,w = np_bgr.shape[:2]
        if min_area > 0 and min_area < 1:
            min_area = min_area * (w * h)
        res = self.model.predict(
            source=np_bgr,
            conf = conf_threshold,
            iou = iou_threshold,
            imgsz = imgsz,
            device=self.device,
            verbose=False,
        )

        r = res[0]

        boxes: List[Tuple[int, int, int, int, float]] = []
        max_conf = 0.0
        if r.boxes is not None and len(r.boxes) > 0:
            for b in r.boxes:
                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                if cls_id == 0:
                    if min_area > 0 and (x2 - x1) * (y2 - y1) < min_area:
                        continue
                    boxes.append((x1, y1, x2, y2, conf))
                    if conf > max_conf:
                        max_conf = conf
        is_diseased = len(boxes) > 0
        return {
            "is_diseased": is_diseased,
            "max_conf": max_conf,
            "boxes": boxes,
            "width": w,
            "height": h,
            "raw_result": r
        } 
               
    def annotate_base64(self, result) -> str: 
        plotted = result.plot()
        rgb = plotted[:, :, ::-1]
        img_pil = Image.fromarray(rgb)
        buf = BytesIO()
        img_pil.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
