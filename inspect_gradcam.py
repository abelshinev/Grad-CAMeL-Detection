
import cv2
import matplotlib.pyplot as plt
import numpy as np

from ultralytics import YOLO
from app.explainability.gradcam import GradCAM

MODEL_PATH = "models/last.pt"
IMAGE_PATH = "xray_00009.png"

model = YOLO(MODEL_PATH)
gradcam = GradCAM(model, target_layer_index=21)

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


# Normalize symmetrically around zero
limit = np.max(np.abs(cam)) + 1e-8

signed_cam = cam / limit

plt.figure(figsize=(8, 6))

plt.imshow(
    signed_cam,
    cmap="seismic",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Signed attribution")
plt.title("Signed Grad-CAM")
plt.axis("off")
plt.show()

plt.figure(figsize=(9, 9))

plt.imshow(image_rgb)
plt.imshow(
    signed_cam,
    cmap="seismic",
    alpha=0.45,
    vmin=-1,
    vmax=1
)

plt.title("Signed Grad-CAM Overlay")
plt.axis("off")
plt.show()


# ==========================================
# GRAD-CAM PERTURBATION TEST
# ==========================================

def get_baton_confidence(image):
    """Run YOLO and return the highest Baton confidence."""

    results = model.predict(
        image,
        imgsz=640,
        conf=0.01,
        rect=False,
        verbose=False
    )

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return 0.0

    class_ids = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()

    baton_scores = confidences[class_ids == class_id]

    if len(baton_scores) == 0:
        return 0.0

    return float(baton_scores.max())


# Original image
original_conf = get_baton_confidence(image)

# Copy image and blur the detected object
object_blurred = image.copy()

x1, y1, x2, y2 = box.astype(int)

roi = object_blurred[y1:y2, x1:x2]

object_blurred[y1:y2, x1:x2] = cv2.GaussianBlur(
    roi,
    (31, 31),
    0
)

# Blur an equally sized background region
background_blurred = image.copy()

# Choose a background region to the left of the detection
bg_x1 = max(0, x1 - (x2 - x1) - 10)
bg_x2 = x1 - 10

bg_y1 = y1
bg_y2 = min(image.shape[0], y2)

if bg_x2 > bg_x1:
    bg_roi = background_blurred[bg_y1:bg_y2, bg_x1:bg_x2]

    background_blurred[bg_y1:bg_y2, bg_x1:bg_x2] = (
        cv2.GaussianBlur(bg_roi, (31, 31), 0)
    )
else:
    raise ValueError("Not enough background space for comparison.")

object_conf = get_baton_confidence(object_blurred)
background_conf = get_baton_confidence(background_blurred)

print("\n========== PERTURBATION TEST ==========")
print(f"Original confidence:  {original_conf:.4f}")
print(f"Object blurred:       {object_conf:.4f}")
print(f"Background blurred:   {background_conf:.4f}")

print("\nConfidence drops:")
print(f"Object:     {original_conf - object_conf:.4f}")
print(f"Background: {original_conf - background_conf:.4f}")


# Visual comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, img, title in zip(
    axes,
    [image, object_blurred, background_blurred],
    ["Original", "Baton region blurred", "Background blurred"]
):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()
