import io
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = BASE_DIR / "training" / "runs" / "apple_v1" / "weights" / "best.pt"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL)))
FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"

SMALL_MAX_PX = int(os.getenv("APPLE_SMALL_MAX_PX", "100"))
MEDIUM_MAX_PX = int(os.getenv("APPLE_MEDIUM_MAX_PX", "180"))

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

app = FastAPI(title="Apple Sorter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def classify_size(width: float, height: float) -> str:
    size_ref = max(width, height)
    if size_ref < SMALL_MAX_PX:
        return "small"
    if size_ref < MEDIUM_MAX_PX:
        return "medium"
    return "large"


@app.get("/")
def index():
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    return {"status": "ok", "model": str(MODEL_PATH.name)}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file")

    raw_bytes = await file.read()
    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image") from exc

    results = model.predict(image, verbose=False)
    detections = []

    for r in results:
        names = r.names
        for box in r.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            cls_id = int(box.cls[0].item())
            label = names.get(cls_id, str(cls_id))
            conf = float(box.conf[0].item())

            detections.append(
                {
                    "label": label,
                    "confidence": round(conf, 4),
                    "width": round(width, 1),
                    "height": round(height, 1),
                    "size": classify_size(width, height),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                }
            )

    return {
        "image_size": {"width": image.width, "height": image.height},
        "count": len(detections),
        "detections": detections,
    }