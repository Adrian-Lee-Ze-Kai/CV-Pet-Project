import cv2 as cv
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

KEY_TO_LABEL = {
    ord("1"): "seal_claw",
    ord("2"): "I",
    ord("3"): "L",
    ord("4"): "O",
    ord("5"): "V",
    ord("6"): "E",
    ord("7"): "YOU",
    ord("8"): "countdown",
}

BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "hand"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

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


def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def main():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        print("Download a Hand Landmarker .task model and place it there.")
        return

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Camera is cooked")
        return

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=vision.RunningMode.IMAGE,
    )

    with vision.HandLandmarker.create_from_options(options) as landmarker:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error! Frame reading problem")
                break

            frame = cv.flip(frame, 1)
            h, w, _ = frame.shape

            rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect(mp_image)

            hand_crop = None

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]

                xs = [lm.x for lm in hand_landmarks]
                ys = [lm.y for lm in hand_landmarks]

                x_min = int(min(xs) * w)
                x_max = int(max(xs) * w)
                y_min = int(min(ys) * h)
                y_max = int(max(ys) * h)

                pad = 30
                x_min = clamp(x_min - pad, 0, w)
                x_max = clamp(x_max + pad, 0, w)
                y_min = clamp(y_min - pad, 0, h)
                y_max = clamp(y_max + pad, 0, h)

                cv.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                hand_crop = frame[y_min:y_max, x_min:x_max]

                for lm in hand_landmarks:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    cv.circle(frame, (px, py), 3, (255, 0, 0), -1)

                cv.putText(
                    frame,
                    "Hand detected",
                    (100, 80),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            else:
                cv.putText(
                    frame,
                    "No hand detected",
                    (100, 80),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv.putText(
                frame,
                "1: seal_claw",
                (20, 30),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv.putText(
                frame,
                "2: I",
                (20, 50),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv.putText(
                frame,
                "3: L",
                (20, 70),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv.putText(
                frame,
                "4: O",
                (20, 90),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv.putText(
                frame,
                "5: V",
                (20, 110),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv.putText(
                frame,
                "6: E",
                (20, 130),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv.putText(
                frame,
                "7: YOU",
                (20, 150),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv.putText(
                frame,
                "8: countdown",
                (20, 170),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv.putText(
                frame,
                "q: quit",
                (20, 190),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )


            cv.imshow("Hand Dataset Capture", frame)

            key = cv.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if key in KEY_TO_LABEL:
                if hand_crop is None or hand_crop.size == 0:
                    print("No hand crop available. Try again.")
                    continue

                label = KEY_TO_LABEL[key]
                filepath = next_filename(label)
                success = cv.imwrite(str(filepath), hand_crop)

                if success:
                    print(f"Saved: {filepath}")
                else:
                    print("Failed to save image.")

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()