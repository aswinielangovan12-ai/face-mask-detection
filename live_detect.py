"""Live face mask detection from the webcam with OpenCV.

Run:  python live_detect.py
Keys: q or Esc = quit, s = save a snapshot to outputs/
"""

import argparse
import sys
import time

import cv2
import numpy as np
import tensorflow as tf

from mask_images import (
    MODEL_PATH,
    PROJECT_DIR,
    UNCERTAIN_BELOW,
    resize_image,
    score_to_prediction,
)

FACE_MARGIN = 0.25  # extra space around each detected face
SMOOTHING = 0.6  # share of the previous score kept each frame (0 = no smoothing)
# OpenCV draws in BGR order.
GREEN, RED, AMBER, WHITE = (34, 139, 34), (40, 40, 200), (0, 140, 215), (255, 255, 255)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    return parser.parse_args()


def open_camera(index):
    """Open the webcam. DirectShow starts faster on Windows."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    if not camera.isOpened():
        camera = cv2.VideoCapture(index)
    return camera


def find_faces(frame, detector):
    """Return square boxes (left, top, right, bottom) around every detected face."""
    height, width = frame.shape[:2]
    # Detect on a smaller grey copy for speed, then scale the boxes back up.
    scale = 480 / max(height, width) if max(height, width) > 480 else 1.0
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

    boxes = []
    for x, y, w, h in faces:
        x, y, w, h = (value / scale for value in (x, y, w, h))
        side = max(w, h) * (1 + 2 * FACE_MARGIN)
        center_x, center_y = x + w / 2, y + h / 2
        boxes.append((
            max(0, int(center_x - side / 2)),
            max(0, int(center_y - side / 2)),
            min(width, int(center_x + side / 2)),
            min(height, int(center_y + side / 2)),
        ))
    return boxes


def mask_scores(classifier, frame, boxes):
    """Classify every face crop in one batch. Returns one With Mask score per box."""
    crops = []
    for left, top, right, bottom in boxes:
        rgb = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB)
        # Same resize as the training notebook. Pixels stay on the 0–255 scale.
        crops.append(resize_image(tf.convert_to_tensor(rgb)))
    batch = tf.stack(crops)
    return classifier(batch, training=False).numpy()[:, 0]


def draw_result(frame, box, score):
    """Draw the face box and a label with the prediction and confidence."""
    label, confidence = score_to_prediction(float(score))
    if confidence < UNCERTAIN_BELOW:
        color, text = AMBER, f"Not sure: {label} {confidence:.0%}"
    else:
        color = GREEN if score > 0.5 else RED
        text = f"{label} {confidence:.0%}"

    left, top, right, bottom = box
    thickness = max(2, (right - left) // 100)
    cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)

    font, font_scale = cv2.FONT_HERSHEY_SIMPLEX, max(0.6, (right - left) / 300)
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, 2)
    label_top = max(0, top - text_h - baseline - 8)
    cv2.rectangle(frame, (left, label_top), (left + text_w + 10, top), color, cv2.FILLED)
    cv2.putText(frame, text, (left + 5, top - baseline - 4), font, font_scale, WHITE, 2,
                cv2.LINE_AA)


def main():
    args = parse_args()

    if not MODEL_PATH.is_file():
        sys.exit(f"Model not found at {MODEL_PATH}. Train it with the notebook first.")
    classifier = tf.keras.models.load_model(MODEL_PATH, compile=False)
    expected = tuple(classifier.input_shape[1:])
    prepared = tuple(resize_image(tf.zeros((10, 10, 3))).shape)
    if expected != prepared:
        sys.exit(f"The saved model expects {expected} images, but mask_images.py prepares "
                 f"{prepared}. Retrain the model with the current notebook.")

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        sys.exit("OpenCV's face detector file could not be loaded.")

    camera = open_camera(args.camera)
    if not camera.isOpened():
        sys.exit(f"Camera {args.camera} could not be opened. Close other apps using it, "
                 "or try --camera 1.")

    window = "Face Mask Detection - q to quit, s to save"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    smoothed = None  # running score of the main face, to stop the label flickering
    last_time = time.perf_counter()
    print("Camera started. Press q or Esc to quit, s to save a snapshot.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from the camera.")
                break
            frame = cv2.flip(frame, 1)  # mirror view feels natural on a webcam

            boxes = find_faces(frame, detector)
            if boxes:
                # Largest face first so smoothing follows the main person.
                boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                scores = mask_scores(classifier, frame, boxes)
                if smoothed is None:
                    smoothed = scores[0]
                smoothed = SMOOTHING * smoothed + (1 - SMOOTHING) * scores[0]
                scores[0] = smoothed
                for box, score in zip(boxes, scores):
                    draw_result(frame, box, score)
            else:
                smoothed = None
                cv2.putText(frame, "No face found - face the camera, good light",
                            (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, AMBER,
                            2, cv2.LINE_AA)

            now = time.perf_counter()
            fps = 1 / max(now - last_time, 1e-6)
            last_time = now
            cv2.putText(frame, f"{fps:.0f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        WHITE, 2, cv2.LINE_AA)

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                out_dir = PROJECT_DIR / "outputs"
                out_dir.mkdir(exist_ok=True)
                path = out_dir / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()