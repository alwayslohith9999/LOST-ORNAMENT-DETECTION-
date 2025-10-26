from ultralytics import YOLO

# Load a pretrained YOLO v11 model (choose n, s, m, l, or x for size)
model = YOLO("yolo11n.pt")

# Train the model
results = model.train(
    data="data.yaml",   # Path to your dataset YAML file
    epochs=50,         # Number of training epochs
    imgsz=640           # Image size
)
