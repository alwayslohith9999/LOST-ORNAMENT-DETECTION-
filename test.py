from ultralytics import YOLO

# Load the trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Run detection on a single image
results = model.predict(
    source="Soubhagya - The Mangalsutra Collection by Tanishq.mp4",   # 🔁 Replace with your actual image name
    save=True,
    project="detection_results",
    name="single_image_output",       # Folder where result is saved
    exist_ok=True
)