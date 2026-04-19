import cv2 as cv
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

KEY_TO_LABEL = {
    ord("1"): "beaver",
    ord("2"): "puffy",
    ord("3"): "surprise",
}

BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "face"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detector.task"


def next_filename(label: str) -> Path:
    label_dir = BASE_DIR / label
    label_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(label_dir.glob(f"{label}_*.jpg"))

    if not existing:
        next_index = 1
    else:
        last_number = int(existing[-1].stem.split("_")[-1])
        next_index = last_number + 1

    return label_dir / f"{label}_{next_index:04d}.jpg"


def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))


def main():
    if not MODEL_PATH.exists():
        print("Face model not found. Download it first.")
        return

    cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("Camera cannot open")
        return

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))

    options = vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=0.6
    )

    with vision.FaceDetector.create_from_options(options) as detector:

        print("Face capture started")
        print("Press 1 for beaver")
        print("Press 2 for puffy")
        print("Press q to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv.flip(frame, 1)
            h, w, _ = frame.shape

            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = detector.detect(mp_image)

            face_crop = None

            if result.detections:
                detection = result.detections[0]
                bbox = detection.bounding_box

                x_min = clamp(bbox.origin_x, 0, w)
                y_min = clamp(bbox.origin_y, 0, h)
                x_max = clamp(x_min + bbox.width, 0, w)
                y_max = clamp(y_min + bbox.height, 0, h)

                cv.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                face_crop = frame[y_min:y_max, x_min:x_max]

                cv.putText(frame, "Face detected", (20, 150),
                           cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv.putText(frame, "No face", (20, 150),
                           cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv.putText(frame, "1: beaver", (20, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv.putText(frame, "2: puffy", (20, 60),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv.putText(frame, "3: surprise", (20, 90),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv.putText(frame, "q: quit", (20, 120),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv.imshow("Face Capture", frame)

            key = cv.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key in KEY_TO_LABEL:
                if face_crop is None or face_crop.size == 0:
                    print("No face detected")
                    continue

                label = KEY_TO_LABEL[key]
                filepath = next_filename(label)

                success = cv.imwrite(str(filepath), face_crop)

                if success:
                    print(f"Saved: {filepath}")
                else:
                    print("Save failed")

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()