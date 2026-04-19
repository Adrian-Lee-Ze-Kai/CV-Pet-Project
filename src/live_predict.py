import cv2 as cv
from pathlib import Path
import mediapipe as mp
import torch

from collections import deque, Counter
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image

VIDEO_MAP = {
    "beaver": "beaver.mov",
    "seal_claw": "seal_claw.mov",
    "countdown": "countdown.mov",
}

IMAGE_MAP = {
    "I": "I.png",
    "L": "L.png",
    "O": "O.png",
    "V": "V.png",
    "E": "E.png",
    "YOU": "YOU.png",
    "puffy": "puffy.png",
    "surprise": "surprise.png",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FACE_MODEL_DIR = PROJECT_ROOT / "models" / "face_classifier"
HAND_MODEL_DIR = PROJECT_ROOT / "models" / "hand_classifier"

FACE_DETECTOR_PATH = PROJECT_ROOT / "models" / "face_detector.task"
HAND_DETECTOR_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

VIDEO_DIR = PROJECT_ROOT/ "assets" / "videos"
IMAGE_DIR = PROJECT_ROOT / "assets" / "images"

prediction_buffer = deque(maxlen=5)
stable_label = "Unknown"

FACE_THRESHOLD = 0.87
HAND_THRESHOLD = 0.65
FACE_CLASS_THRESHOLDS = {
    "puffy": 0.87,
}

video_cap = None
current_label = None
current_image_label = None

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))


def predict_crop(crop_bgr, processor, model, device, threshold, threshold_map=None):
    """
    Returns:
        label (str)
        confidence (float)
        accepted (bool)
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return "Unknown", 0.0, False

    pil_image = Image.fromarray(cv.cvtColor(crop_bgr, cv.COLOR_BGR2RGB))
    inputs = processor(images=pil_image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_idx].item()

    label = model.config.id2label[pred_idx]
    effective_threshold = threshold

    if threshold_map is not None and label in threshold_map:
        effective_threshold = threshold_map[label]

    if confidence >= effective_threshold:
        return label, confidence, True

    return "Unknown", confidence, False


def main():
    required_paths = [
        FACE_MODEL_DIR,
        HAND_MODEL_DIR,
        FACE_DETECTOR_PATH,
        HAND_DETECTOR_PATH,
    ]

    for p in required_paths:
        if not p.exists():
            print(f"Missing required path: {p}")
            return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    face_processor = AutoImageProcessor.from_pretrained(str(FACE_MODEL_DIR))
    face_model = AutoModelForImageClassification.from_pretrained(str(FACE_MODEL_DIR))
    face_model.to(device)
    face_model.eval()

    hand_processor = AutoImageProcessor.from_pretrained(str(HAND_MODEL_DIR))
    hand_model = AutoModelForImageClassification.from_pretrained(str(HAND_MODEL_DIR))
    hand_model.to(device)
    hand_model.eval()

    face_base_options = python.BaseOptions(model_asset_path=str(FACE_DETECTOR_PATH))
    face_options = vision.FaceDetectorOptions(
        base_options=face_base_options,
        min_detection_confidence=0.6,
    )

    hand_base_options = python.BaseOptions(model_asset_path=str(HAND_DETECTOR_PATH))
    hand_options = vision.HandLandmarkerOptions(
        base_options=hand_base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=vision.RunningMode.IMAGE,
    )

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    with vision.FaceDetector.create_from_options(face_options) as face_detector, \
         vision.HandLandmarker.create_from_options(hand_options) as hand_detector:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame.")
                break

            frame = cv.flip(frame, 1)
            h, w, _ = frame.shape

            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            final_label = "Unknown"
            final_confidence = 0.0
            final_source = ""

            face_label = "Unknown"
            face_confidence = 0.0
            face_ok = False

            hand_label = "Unknown"
            hand_confidence = 0.0
            hand_ok = False


            face_result = face_detector.detect(mp_image)

            if face_result.detections:
                detection = face_result.detections[0]
                bbox = detection.bounding_box

                fx_min = clamp(bbox.origin_x, 0, w)
                fy_min = clamp(bbox.origin_y, 0, h)
                fx_max = clamp(fx_min + bbox.width, 0, w)
                fy_max = clamp(fy_min + bbox.height, 0, h)

                cv.rectangle(frame, (fx_min, fy_min), (fx_max, fy_max), (0, 255, 0), 2)

                face_crop = frame[fy_min:fy_max, fx_min:fx_max]

                face_label, face_confidence, face_ok = predict_crop(
                    face_crop,
                    face_processor,
                    face_model,
                    device,
                    FACE_THRESHOLD,
                    threshold_map=FACE_CLASS_THRESHOLDS,
                )

                face_text = f"Face: {face_label} ({face_confidence:.2f})"
                cv.putText(
                    frame,
                    face_text,
                    (fx_min, max(30, fy_min - 10)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            hand_result = hand_detector.detect(mp_image)

            if hand_result.hand_landmarks:
                hand_landmarks = hand_result.hand_landmarks[0]

                xs = [lm.x for lm in hand_landmarks]
                ys = [lm.y for lm in hand_landmarks]

                hx_min = int(min(xs) * w)
                hx_max = int(max(xs) * w)
                hy_min = int(min(ys) * h)
                hy_max = int(max(ys) * h)

                pad = 30
                hx_min = clamp(hx_min - pad, 0, w)
                hx_max = clamp(hx_max + pad, 0, w)
                hy_min = clamp(hy_min - pad, 0, h)
                hy_max = clamp(hy_max + pad, 0, h)

                cv.rectangle(frame, (hx_min, hy_min), (hx_max, hy_max), (255, 0, 0), 2)

                for lm in hand_landmarks:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    cv.circle(frame, (px, py), 3, (255, 0, 0), -1)

                hand_crop = frame[hy_min:hy_max, hx_min:hx_max]

                hand_label, hand_confidence, hand_ok = predict_crop(
                    hand_crop,
                    hand_processor,
                    hand_model,
                    device,
                    HAND_THRESHOLD,
                )

                hand_text = f"Hand: {hand_label} ({hand_confidence:.2f})"
                cv.putText(
                    frame,
                    hand_text,
                    (hx_min, max(30, hy_min - 10)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2,
                )

            if hand_ok:
                final_label = hand_label
                final_confidence = hand_confidence
                final_source = "HAND"
            elif face_ok:
                final_label = face_label
                final_confidence = face_confidence
                final_source = "FACE"
            else:
                final_label = "Unknown"
                final_confidence = 0.0
                final_source = "NONE"

            prediction_buffer.append(final_label)

            label_counts = Counter(prediction_buffer)
            most_common_label, most_common_count = label_counts.most_common(1)[0]

            if most_common_count >= 3:
                stable_label = most_common_label
            else:
                stable_label = "Unknown"

            global video_cap, current_label

            if stable_label in VIDEO_MAP and stable_label != "Unknown":

                if stable_label != current_label:
                    video_path = VIDEO_DIR / VIDEO_MAP[stable_label]

                    if video_cap is not None:
                        video_cap.release()

                    video_cap = cv.VideoCapture(str(video_path))
                    current_label = stable_label


                if video_cap is not None:
                    ret_vid, frame_vid = video_cap.read()

                    if not ret_vid:
                        video_cap.set(cv.CAP_PROP_POS_FRAMES, 0)
                        ret_vid, frame_vid = video_cap.read()

                    if ret_vid:
                        frame_vid = cv.resize(frame_vid, (400, 400))
                        cv.imshow("Animation", frame_vid)

            else:
                if video_cap is not None:
                    video_cap.release()
                    video_cap=None
                    current_label=None
                    cv.destroyWindow("Animation")

            if stable_label in IMAGE_MAP and stable_label != "Unknown":

                image_path = IMAGE_DIR / IMAGE_MAP[stable_label]

                if image_path.exists():
                    display_img = cv.imread(str(image_path))

                    if display_img is not None:
                        display_img = cv.resize(display_img, (400, 400))
                        cv.imshow("Mapped Image", display_img)

            else:
                try:
                    cv.destroyWindow("Mapped Image")
                except cv.error:
                    pass

            cv.putText(
                frame,
                f"FINAL: {stable_label} [{final_source}]",
                (20, 30),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

            if final_source != "NONE":
                cv.putText(
                    frame,
                    f"Confidence: {final_confidence:.2f}",
                    (20, 60),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv.putText(
                frame,
                "Press q to quit",
                (20, 90),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

            cv.imshow("Combined Face and Hand Prediction", frame)

            key = cv.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()