import io
import os
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(r"D:\apple-sorter")
MODEL_PATH = BASE_DIR / r"training\runs\apple_v1\weights\best.pt"
FRONTEND_FILE = BASE_DIR / r"frontend\index.html"

SMALL_MAX_PX = float(os.getenv("APPLE_SMALL_MAX_PX", "100"))
MEDIUM_MAX_PX = float(os.getenv("APPLE_MEDIUM_MAX_PX", "180"))

app = FastAPI(title="Apple Sorter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO(str(MODEL_PATH))


def classify_size(width: float, height: float) -> str:
    side = max(width, height)
    if side < SMALL_MAX_PX:
        return "small"
    if side < MEDIUM_MAX_PX:
        return "medium"
    return "large"


@app.get("/")
def root():
    return FileResponse(FRONTEND_FILE)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img_w, img_h = img.size

    results = model.predict(img, conf=0.25, imgsz=640, device="cpu", verbose=False)
    boxes = results[0].boxes

    detections = []
    counts = {"small": 0, "medium": 0, "large": 0}

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0].item())
        w = x2 - x1
        h = y2 - y1
        size = classify_size(w, h)
        counts[size] += 1

        detections.append({
            "class": "apple",
            "confidence": round(conf, 3),
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "width_px": round(w, 1),
            "height_px": round(h, 1),
            "size": size,
        })

    return {
        "image_width": img_w,
        "image_height": img_h,
        "thresholds_px": {"small_max": SMALL_MAX_PX, "medium_max": MEDIUM_MAX_PX},
        "total": len(detections),
        "counts": counts,
        "detections": detections,
    }