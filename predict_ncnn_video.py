
from ultralytics import YOLO

# Load exported NCNN model
model = YOLO(
    r"runs\detect\train\weights\best_ncnn_model"
)

# Run pothole detection on video
results = model.predict(
    source="road_video.mp4",
    imgsz=640,
    conf=0.4,
    save=True,
    show=False
)

print("NCNN video inference completed successfully.")
