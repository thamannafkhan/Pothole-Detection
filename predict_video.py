
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model.predict(
    source="road_video.mp4",
    conf=0.4,
    save=True,
    show=False
)

print("Video prediction completed successfully.")
