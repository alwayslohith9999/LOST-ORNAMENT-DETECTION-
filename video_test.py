import cv2
from ultralytics import YOLO
import os

# Load your trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Create output folder
output_dir = "detection_results/webcam_output"
os.makedirs(output_dir, exist_ok=True)

# Set up webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

# Get webcam resolution
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = 20

# Define output video path
output_path = os.path.join(output_dir, "webcam_output.mp4")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

print("🔴 Press 'q' to stop recording.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Perform detection on current frame
    results = model.predict(source=frame, imgsz=640, conf=0.25, verbose=False)

    # Get the annotated image (with boxes)
    annotated_frame = results[0].plot()

    # Write frame to output file
    out.write(annotated_frame)

    # Show live window
    cv2.imshow("Jewellery Detection (Press 'q' to quit)", annotated_frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ Video saved at: {output_path}")