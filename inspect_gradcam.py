
import cv2
import matplotlib.pyplot as plt
import numpy as np

from ultralytics import YOLO
from app.explainability.gradcam import GradCAM

MODEL_PATH = "models/last.pt"
IMAGE_PATH = "xray_00009.png"

model = YOLO(MODEL_PATH)
gradcam = GradCAM(model, target_layer_index=20)

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

# Run normal detection
results = model.predict(
    image,
    imgsz=640,
    conf=0.25,
    rect=False,
    verbose=False
)

detections = results[0].boxes

if len(detections) == 0:
    raise RuntimeError("No detections found.")

# Select highest-confidence detection
best_idx = int(detections.conf.argmax().item())

box = detections.xyxy[best_idx].cpu().numpy()
class_id = int(detections.cls[best_idx].item())
confidence = float(detections.conf[best_idx].item())

# Generate detection-specific Grad-CAM
cam, metadata = gradcam.generate(
    image,
    box,
    class_id
)

# Normalize defensively
cam = np.asarray(cam, dtype=np.float32)

# Detection bounding box
x1, y1, x2, y2 = box.astype(int)

# Create object-region mask
mask = np.zeros(cam.shape, dtype=bool)
mask[y1:y2, x1:x2] = True

inside = cam[mask]
outside = cam[~mask]

print("\n========== CAM ANALYSIS ==========")

print("CAM mean:", cam.mean())
print("CAM maximum:", cam.max())

print("Inside bounding box:")
print("Mean:", inside.mean())
print("Maximum:", inside.max())

print("\nOutside bounding box:")
print("Mean:", outside.mean())
print("Maximum:", outside.max())

print("\nActivation concentration:")
print("Inside ratio:", inside.mean() / (cam.mean() + 1e-8))

# Create overlay
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

heatmap = cv2.applyColorMap(
    np.uint8(cam * 255),
    cv2.COLORMAP_JET
)

heatmap = cv2.cvtColor(
    heatmap,
    cv2.COLOR_BGR2RGB
)

overlay = cv2.addWeighted(
    image_rgb, 0.55,
    heatmap, 0.45,
    0
)

# Draw bounding box
x1, y1, x2, y2 = box.astype(int)

cv2.rectangle(
    overlay,
    (x1, y1),
    (x2, y2),
    (255, 255, 255),
    2
)

class_name = model.names[class_id]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(image_rgb)
axes[0].set_title("Original X-ray")

axes[1].imshow(cam, cmap="jet")
axes[1].set_title("Detection-specific Grad-CAM")

axes[2].imshow(overlay)
axes[2].set_title(
    f"{class_name} | Confidence: {confidence:.2f}"
)

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

print("Class:", class_name)
print("Confidence:", confidence)
print("Grad-CAM metadata:", metadata)

# Find strongest activation
max_y, max_x = np.unravel_index(
    np.argmax(cam),
    cam.shape
)

x1, y1, x2, y2 = box.astype(int)

print("\n========== SPATIAL DIAGNOSTICS ==========")

print("Image dimensions:", image.shape[:2])
print("Detection box:", (x1, y1, x2, y2))
print("CAM dimensions:", cam.shape)

print("Maximum activation location:", (max_x, max_y))

inside_box = (
    x1 <= max_x < x2 and
    y1 <= max_y < y2
)

print("Maximum activation inside box:", inside_box)