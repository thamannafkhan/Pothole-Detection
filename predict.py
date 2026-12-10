from ultralytics import YOLO
model = YOLO("runs/detect/train/weights/best.pt")
results = model.predict(source="test.jpg", conf=0.4, save=True)
print("Predictions complete")