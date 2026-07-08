import cv2
from ultralytics import YOLO


# -----------------------------
# Load Fine-tuned Model
# -----------------------------
model = YOLO(
    "E:/new/dataset/MaritimeThermalYolo/thermal_ship_detection-2/weights/best.pt"
)


# -----------------------------
# Thermal Image Preprocessing
# -----------------------------
def preprocess_thermal(frame):
    """
    Apply the same preprocessing used during training.
    CLAHE + Bilateral Filter
    """

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # CLAHE (Contrast Enhancement)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(gray)

    # Bilateral Filter (Noise Reduction)
    filtered = cv2.bilateralFilter(
        enhanced,
        d=9,
        sigmaColor=75,
        sigmaSpace=75
    )

    # Convert back to 3 channels
    processed = cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)

    return processed


# -----------------------------
# Video Input
# -----------------------------
cap = cv2.VideoCapture("vidssave.com Thermal Tugboat! 1080P.mp4")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# -----------------------------
# Output Video
# -----------------------------
out = cv2.VideoWriter(
    "yolo26FineTunedModel_Output3.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (width, height)
)


# -----------------------------
# Inference Loop
# -----------------------------
while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # Apply preprocessing
    processed_frame = preprocess_thermal(frame)

    # Tracking
    results = model.track(
        processed_frame,
        persist=True,
        tracker="botsort.yaml",
        conf=0.25,
        iou=0.45,
        verbose=False
    )

    annotated_frame = results[0].plot()

    out.write(annotated_frame)

cap.release()
out.release()

print("Tracking completed!")
print("Output saved as: botsort_yolo26x_output_video3.mp4")