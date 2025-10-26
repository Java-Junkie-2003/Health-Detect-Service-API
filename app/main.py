# main.py
import os
import base64
from io import BytesIO
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from dotenv import load_dotenv
from app.inference import YoloDiseaseModel
from app.schemas import PredictResponse, Box  # giữ nguyên response_model

# ==== RAG / Gemini ====
from google import genai
from google.genai import types

MODEL_PATH = os.getenv("MODEL_PATH", "./models/best.pt")
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY", "")
model = YoloDiseaseModel(MODEL_PATH)

app = FastAPI(title="Bok choy Disease Detector", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

@app.get('/health')
def health():
    return {"status": "ok", "device": model.device}

def _ask_gemini_with_image(image_bytes: bytes, meta: dict) -> str:
    if not GOOGLE_API_KEY:
        return ""
    client = genai.Client(api_key=GOOGLE_API_KEY)
    MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    context_lines = [
        f"YOLO is_diseased: {meta.get('is_diseased')}",
        f"YOLO max_confidence: {meta.get('max_confidence')}",
        f"YOLO num_detections: {meta.get('num_detections')}",
        f"Image size: {meta.get('image_width')}x{meta.get('image_height')}",
        f"threshold_conf: {meta.get('threshold_conf')}",
    ]
    for i, b in enumerate(meta.get("boxes", []), 1):
        context_lines.append(
            f"Box#{i}: ({b['x1']},{b['y1']},{b['x2']},{b['y2']}), conf={b['conf']}"
        )

    system_instruction = (
        "You are a plant pathology assistant for Brassica (bok choy). "
        "Analyze the annotated image (rectangles show suspicious regions). "
        "Be concise and avoid over-diagnosis beyond visible evidence."
        "Also, re-evaluate based on your own understanding and not 100% on the data provided"
    )
    user_prompt = (
        "Given the annotated image of bok choy leaves, determine whether disease signs are present.\n"
        "If sick, describe the visible symptoms and suggest possible illnesses with a brief explanation. Also answer in one sentence\n"
        "Context from detector:\n" + "\n".join(context_lines) + "\n"
        "Finally transform result to vietnamese. Only reply result vietnamese (not include english)"
        "Please answer clearly with just one sentence."
    )

    try:
        resp = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                system_instruction,
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                user_prompt,
            ],
        )
        return (resp.text or "").strip()
    except Exception:
        return ""

@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    conf_threshold: float = Query(0.25, ge=0.01, le=0.99),
    iou_threshold: float = Query(0.5, ge=0.1, le=0.9),
    imgsz: int = Query(640, ge=320, le=1920),
    min_area: float = Query(0.0, ge=0.0),
    # return_image: bool = Query(True),
):
    raw = await file.read()
    try:
        pil_img = Image.open(BytesIO(raw)).convert("RGB")
    except Exception:
        return {
            "is_diseased": False,
            "max_confidence": 0.0,
            "num_detections": 0,
            "image_width": 0,
            "image_height": 0,
            "threshold_conf": conf_threshold,
            "boxes": [],
            "annotated_image_base64": None,
            "prediction_text": ""
        }

    out = model.predict(
        pil_img,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        imgsz=imgsz,
        min_area=min_area
    )

    # Chuẩn hoá boxes cho schema
    boxes = [
        Box(cls="diseased", conf=conf, x1=x1, y1=y1, x2=x2, y2=y2)
        for (x1, y1, x2, y2, conf) in out["boxes"]
    ]

    # Annotate CHỈ khi client yêu cầu; vẫn optional trong response_model
    annotated_b64 = None
    # if return_image:
    annotated_b64 = model.annotate_base64(out["raw_result"])

    # Gọi Gemini nếu có bệnh; ưu tiên dùng ảnh annotated (nếu có), ngược lại có thể dùng ảnh gốc
    gemini_text = ""
    if out["is_diseased"]:
        img_bytes = None
        if annotated_b64:
            img_bytes = base64.b64decode(annotated_b64)
        # không return ảnh, chỉ dùng nội bộ cho Gemini; nếu không có annotated thì thôi
        if img_bytes:
            meta = {
                "is_diseased": out["is_diseased"],
                "max_confidence": out["max_conf"],
                "num_detections": len(boxes),
                "image_width": out["width"],
                "image_height": out["height"],
                "threshold_conf": conf_threshold,
                "boxes": [b.model_dump() for b in boxes],  
            }
            gemini_text = _ask_gemini_with_image(img_bytes, meta)

    return {
        "is_diseased": out["is_diseased"],
        "max_confidence": out["max_conf"],
        "num_detections": len(boxes),
        "image_width": out["width"],
        "image_height": out["height"],
        "threshold_conf": conf_threshold,
        "boxes": boxes, 
        "prediction_text": gemini_text,              
    }
