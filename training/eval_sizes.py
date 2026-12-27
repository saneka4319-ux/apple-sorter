from pathlib import Path
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = r"D:\apple-sorter\training\runs\apple_v1\weights\best.pt"
IMAGES_DIR = Path(r"D:\apple-sorter\data\test\images")
LABELS_DIR = Path(r"D:\apple-sorter\data\test\labels")

def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

model = YOLO(MODEL_PATH)

w_errors = []
h_errors = []
matched = 0
total_gt = 0

for img_path in IMAGES_DIR.glob("*.*"):
    if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        continue
    label_path = LABELS_DIR / f"{img_path.stem}.txt"
    if not label_path.exists():
        continue

    w_img, h_img = Image.open(img_path).size

    gt_boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, xc, yc, bw, bh = map(float, parts[:5])
        x1 = (xc - bw / 2) * w_img
        y1 = (yc - bh / 2) * h_img
        x2 = (xc + bw / 2) * w_img
        y2 = (yc + bh / 2) * h_img
        gt_boxes.append((x1, y1, x2, y2))

    total_gt += len(gt_boxes)
    if not gt_boxes:
        continue

    results = model.predict(str(img_path), conf=0.25, imgsz=640, device="cpu", verbose=False)
    pred_boxes = results[0].boxes.xyxy.tolist()

    used = set()
    for gt in gt_boxes:
        best_iou = 0.0
        best_idx = -1
        for i, pr in enumerate(pred_boxes):
            if i in used:
                continue
            score = iou(gt, pr)
            if score > best_iou:
                best_iou = score
                best_idx = i
        if best_idx != -1 and best_iou >= 0.5:
            used.add(best_idx)
            pr = pred_boxes[best_idx]
            w_errors.append(abs((pr[2] - pr[0]) - (gt[2] - gt[0])))
            h_errors.append(abs((pr[3] - pr[1]) - (gt[3] - gt[1])))
            matched += 1

print(f"Всего объектов в разметке (test): {total_gt}")
print(f"Совпало (IoU >= 0.5): {matched}")
if matched > 0:
    print(f"MAE ширины (px): {sum(w_errors) / matched:.2f}")
    print(f"MAE высоты (px): {sum(h_errors) / matched:.2f}")