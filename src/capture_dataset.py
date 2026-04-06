import cv2 as cv
import os
from pathlib import Path

KEY_TO_LABEL={
    ord("1"):"beaver",
    ord("2"):"puffy",
    ord("3"):"seal_claw"
}

BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

def next_filename(label: str) -> Path:
    label_dir = BASE_DIR / label
    existing = list(label_dir.glob("*.jpg"))
    next_index = len(existing) + 1
    return label_dir / f"{label}_{next_index:04d}.jpg"

def main():
    cap=cv.VideoCapture(0)
    if not cap.isOpened():
        print("Error opening camera!")
        return

    while True:
        ret,frame= cap.read()
        if not ret:
            print("Error reading frame!")
            break
        frame=cv.flip(frame,1)

        cv.putText(frame, "1: beaver", (20, 30),
                    cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv.putText(frame, "2: puffy", (20, 60),
                    cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv.putText(frame, "3: seal_claw", (20, 90),
                    cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv.putText(frame, "q: quit", (20, 120),
                    cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv.imshow("Capture Dataset", frame)
        key = cv.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        if key in KEY_TO_LABEL:
            label = KEY_TO_LABEL[key]
            filepath = next_filename(label)
            cv.imwrite(str(filepath), frame)
            print(f"Saved: {filepath}")
            
    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()