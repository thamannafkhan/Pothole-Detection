from ultralytics import YOLO
model = YOLO("yolov8n.pt")
results = model.train(data="Pothole-1/data.yaml", epochs=25, imgsz=640)