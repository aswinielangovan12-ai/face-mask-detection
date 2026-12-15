"""Check for a face mask live from the webcam, or from one photo, with the trained CNN."""

import io
import math
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont, ImageOps

from mask_images import (
    MODEL_PATH,
    PROJECT_NAME,
    UNCERTAIN_BELOW,
    decode_rgb,
    resize_image,
    score_to_prediction,
)
from live_detect import SMOOTHING, draw_result, find_faces, mask_scores, open_camera

MASK_COLOR = (34, 139, 34)  # green
NO_MASK_COLOR = (200, 40, 40)  # red
UNCERTAIN_COLOR = (215, 140, 0)  # amber
FACE_MARGIN = 0.25  # extra space around the detected face, as a share of its size

st.set_page_config(page_title=PROJECT_NAME, page_icon="😷", layout="centered")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("How it works")
    st.markdown(
        "**Live camera** checks every face in the webcam video continuously.\n\n"
        "For a single photo:\n"
        "1. Upload a JPG or PNG photo of **one face**, or take one with the camera.\n"
        "2. The face is found and cropped, like the close-up faces used in training.\n"
        "3. The crop is resized and the CNN returns a *With Mask* score between 0 and 1.\n"
        "4. The predicted class and its confidence are shown."
    )
    crop_enabled = st.toggle("Crop the face automatically", value=True)
    st.header("Tips for good results")
    st.markdown(
        "- Face should be clear and front-facing\n"
        "- Good lighting, no heavy blur\n"
        "- Only one person in the photo"
    )

# ---------- Header ----------
st.title(f"😷 {PROJECT_NAME}")
st.write("Upload a clear photo of one face to check whether the person is wearing a mask.")


@st.cache_resource(max_entries=1)
def load_classifier(model_path, model_revision):
    """Reuse the model until the saved file changes."""
    # Prediction only needs the model architecture and learned weights.
    return tf.keras.models.load_model(model_path, compile=False)


@st.cache_resource
def load_face_detector():
    """OpenCV's frontal-face detector, or None when its file is missing."""
    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(path))
    return None if detector.empty() else detector


def find_face(picture, detector):
    """Return a square box (left, top, right, bottom) around the largest face, or None."""
    gray = cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2GRAY)
    smallest = max(40, min(picture.size) // 10)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(smallest, smallest)
    )
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    # Make the box square and add a margin so the chin and forehead stay in view.
    side = max(w, h) * (1 + 2 * FACE_MARGIN)
    center_x, center_y = x + w / 2, y + h / 2
    left = max(0, round(center_x - side / 2))
    top = max(0, round(center_y - side / 2))
    right = min(picture.width, round(center_x + side / 2))
    bottom = min(picture.height, round(center_y + side / 2))
    return left, top, right, bottom


def predict_mask_score(classifier, model_input):
    """Average the scores of the image and its mirror image for a steadier result."""
    batch = tf.stack([model_input, tf.image.flip_left_right(model_input)])
    scores = classifier(batch, training=False).numpy()[:, 0]
    return float(scores.mean())


def is_mask_label(label):
    """True when the helper's label means the person wears a mask."""
    text = label.lower()
    return not any(word in text for word in ("without", "no mask", "no_mask"))


def load_font(size):
    """Default PIL font at a readable size (older Pillow ignores the size)."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def open_original(data):
    """Open the uploaded file at full resolution, upright and in RGB."""
    picture = Image.open(io.BytesIO(data))
    picture = ImageOps.exif_transpose(picture)  # fix phone-camera rotation
    return picture.convert("RGB")


def annotate_prediction(picture, text, color, face_box=None):
    """Draw the result on the original photo without lowering its resolution."""
    picture = picture.copy()
    short_side = min(picture.size)

    # Mark the face the model looked at.
    if face_box is not None:
        ImageDraw.Draw(picture).rectangle(
            face_box, outline=color, width=max(3, round(short_side * 0.008))
        )

    # Border and banner grow with the photo so they look the same at any size.
    border = max(4, round(short_side * 0.015))
    framed = ImageOps.expand(picture, border=border, fill=color)

    banner_height = max(40, round(short_side * 0.09))
    canvas = Image.new("RGB", (framed.width, framed.height + banner_height), color)
    canvas.paste(framed, (0, 0))
    draw = ImageDraw.Draw(canvas)

    font_size = round(banner_height * 0.55)
    font = load_font(font_size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    # Shrink the text if it is wider than the photo.
    while right - left > canvas.width * 0.9 and font_size > 10:
        font_size -= 2
        font = load_font(font_size)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)

    x = (canvas.width - (right - left)) / 2 - left
    y = framed.height + (banner_height - (bottom - top)) / 2 - top
    draw.text((x, y), text, fill="white", font=font)
    return canvas


def to_png_bytes(picture):
    """Encode a PIL image as lossless PNG for download."""
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return buffer.getvalue()


def run_live_camera():
    """Show the webcam and label every face as With Mask or Without Mask in real time."""
    st.write("Turn on the camera. Every face is checked continuously, without taking a photo.")
    toggle_col, camera_col = st.columns([2, 1])
    running = toggle_col.toggle("Start live camera")
    camera_index = camera_col.number_input(
        "Camera number", min_value=0, max_value=5, value=0, help="Try 1 if 0 does not work."
    )
    frame_slot = st.empty()
    status_slot = st.empty()
    if not running:
        st.caption("The camera is off. Turn on the switch to start.")
        return

    try:
        classifier = load_classifier(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except (OSError, ValueError, TypeError):
        st.error("The saved classifier could not be loaded. Rerun the training notebook.")
        return
    expected = tuple(classifier.input_shape[1:])
    prepared = tuple(resize_image(tf.zeros((10, 10, 3))).shape)
    if expected != prepared:
        st.error(f"The saved model expects {expected} images, but mask_images.py prepares "
                 f"{prepared}. Retrain the model with the current notebook.")
        return

    detector = load_face_detector()
    if detector is None:
        st.error("OpenCV's face detector could not be loaded.")
        return

    camera = open_camera(int(camera_index))
    if not camera.isOpened():
        st.error(f"Camera {camera_index} could not be opened. Close other apps using it, "
                 "or try another camera number.")
        return

    smoothed = None  # running score of the main face, to stop the label flickering
    last_time = time.perf_counter()
    try:
        # Runs until the switch is turned off. Streamlit then stops this loop.
        while True:
            ok, frame = camera.read()
            if not ok:
                status_slot.error("Could not read from the camera.")
                break
            frame = cv2.flip(frame, 1)  # mirror view feels natural on a webcam

            boxes = find_faces(frame, detector)
            if boxes:
                # Largest face first so smoothing follows the main person.
                boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                scores = mask_scores(classifier, frame, boxes)
                smoothed = scores[0] if smoothed is None else (
                    SMOOTHING * smoothed + (1 - SMOOTHING) * scores[0]
                )
                scores[0] = smoothed
                for box, score in zip(boxes, scores):
                    draw_result(frame, box, score)

                label, confidence = score_to_prediction(float(smoothed))
                message = f"**{label}**: {confidence:.1%} confidence · {len(boxes)} face(s)"
                if confidence < UNCERTAIN_BELOW:
                    status_slot.warning(f"🤔 Not sure, leaning {message}")
                elif is_mask_label(label):
                    status_slot.success(f"✅ {message}")
                else:
                    status_slot.error(f"⚠️ {message}")
            else:
                smoothed = None
                status_slot.info("No face found. Face the camera in good light.")

            now = time.perf_counter()
            fps = 1 / max(now - last_time, 1e-6)
            last_time = now
            cv2.putText(frame, f"{fps:.0f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
    finally:
        camera.release()


# ---------- Checks and upload ----------
if not MODEL_PATH.is_file():
    st.info("Run the training notebook through step 9 to create models/face_mask_cnn.keras.")
    st.stop()

source = st.radio(
    "Photo source",
    ["Live camera", "Upload a photo", "Take a photo with the camera"],
    horizontal=True,
)
if source == "Live camera":
    run_live_camera()
    st.stop()

if source == "Upload a photo":
    uploaded_image = st.file_uploader("Face photo", type=["jpg", "jpeg", "png"])
else:
    # The browser asks for camera permission the first time.
    uploaded_image = st.camera_input("Look at the camera and take a photo")

if uploaded_image is None:
    st.caption("Waiting for a photo…")
    st.stop()

try:
    original = open_original(uploaded_image.getvalue())
    # Confirms TensorFlow can read the file the same way the notebook does.
    decode_rgb(uploaded_image.getvalue())
except (tf.errors.InvalidArgumentError, OSError):
    st.error("The image could not be read. Try another JPG or PNG file.")
    st.stop()

# Crop the face so the model sees a close-up, like the training images.
face_box = None
if crop_enabled:
    detector = load_face_detector()
    if detector is None:
        st.warning("The face detector could not be loaded, so the whole photo is used.")
    else:
        face_box = find_face(original, detector)
        if face_box is None:
            st.info("No face was detected, so the whole photo is used. "
                    "Masks can hide the face from the detector. A close crop works best.")

model_view = original.crop(face_box) if face_box else original
# Same resize as the training notebook. Pixels stay on the 0–255 scale.
model_input = resize_image(tf.convert_to_tensor(np.asarray(model_view)))

try:
    # The file timestamp changes the cache key when a new model is saved.
    classifier = load_classifier(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except (OSError, ValueError, TypeError):
    st.error("The saved classifier could not be loaded. Rerun step 9 in the notebook.")
    st.stop()

expected_shape = tuple(classifier.input_shape[1:])
if expected_shape != tuple(model_input.shape):
    st.error(f"The saved model expects {expected_shape} images, but mask_images.py prepares "
             f"{tuple(model_input.shape)}. Retrain the model with the current notebook.")
    st.stop()

# ---------- Prediction ----------
with st.spinner("Classifying the image…"):
    mask_score = predict_mask_score(classifier, model_input)

if not math.isfinite(mask_score) or not 0 <= mask_score <= 1:
    st.error("The classifier returned an invalid score. Save a newly trained model and retry.")
    st.stop()

# The sigmoid returns the With Mask score. The helper selects its class.
label, confidence = score_to_prediction(mask_score)
wearing_mask = is_mask_label(label)
uncertain = confidence < UNCERTAIN_BELOW

if uncertain:
    banner_color, banner_text = UNCERTAIN_COLOR, f"Not sure: {label}  |  {confidence:.1%}"
else:
    banner_color = MASK_COLOR if wearing_mask else NO_MASK_COLOR
    banner_text = f"{label}  |  {confidence:.1%}"

# ---------- Uploaded photo vs predicted photo ----------
st.divider()
left_col, right_col = st.columns(2, gap="large")

with left_col:
    st.subheader("📤 Uploaded photo")
    st.image(original, caption=f"{uploaded_image.name} ({original.width} × {original.height})")

with right_col:
    st.subheader("🧠 Predicted photo")
    annotated = annotate_prediction(original, banner_text, banner_color, face_box)
    caption = "Box shows the face the model checked" if face_box else "Whole photo was checked"
    st.image(annotated, caption=caption)
    st.download_button(
        "Download predicted photo",
        data=to_png_bytes(annotated),
        file_name="prediction.png",
        mime="image/png",
    )

# ---------- Result summary ----------
st.divider()
if uncertain:
    st.warning(f"🤔 **Not sure, leaning {label}.** The confidence is below "
               f"{UNCERTAIN_BELOW:.0%}. Try a clearer, closer, front-facing photo.")
elif wearing_mask:
    st.success(f"✅ **{label}**: the person appears to be wearing a mask.")
else:
    st.error(f"⚠️ **{label}**: the person does not appear to be wearing a mask.")

metric_col, conf_col = st.columns([1, 2])
with metric_col:
    st.metric("Prediction", label)
with conf_col:
    st.write(f"**Confidence:** {confidence:.1%}")
    st.progress(min(max(confidence, 0.0), 1.0))
    st.caption("Confidence is the model's score for its predicted class.")

with st.expander("Score details"):
    st.write(f"With Mask score: **{mask_score:.3f}**")
    st.progress(mask_score)
    st.write(f"Without Mask score: **{1 - mask_score:.3f}**")
    st.progress(1 - mask_score)
    height, width = int(model_input.shape[0]), int(model_input.shape[1])
    st.caption(f"Model input size: {width} × {height} pixels, RGB. "
               "The score is the average of the image and its mirror image.")
    cnn_view = Image.fromarray(np.clip(model_input.numpy(), 0, 255).astype(np.uint8))
    st.image(cnn_view, caption="Image the CNN actually classified", width=192)