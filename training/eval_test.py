from ultralytics import YOLO

model = YOLO(r"D:\apple-sorter\training\runs\apple_v1\weights\best.pt")

metrics = model.val(
    data=r"D:\apple-sorter\data\data.yaml",
    split="test",
    imgsz=640,
    device="cpu",
)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)

model.predict(
    source=r"D:\apple-sorter\data\test\images",
    conf=0.25,
    imgsz=640,
    device="cpu",
    save=True,
    project=r"D:\apple-sorter\training\runs",
    name="test_preds",
)