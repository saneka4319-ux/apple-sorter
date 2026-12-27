from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.train(
    data=r"D:\apple-sorter\data\data.yaml",
    epochs=10,
    imgsz=640,
    batch=8,
    device="cpu",
    project=r"D:\apple-sorter\training\runs",
    name="apple_v1",
)