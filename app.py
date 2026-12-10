"""Upload one face image and classify it with the trained CNN."""

import io
import math

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont, ImageOps

from mask_images import (
    MODEL_PATH,
    PROJECT_NAME,
    decode_rgb,
    resize_image,
    score_to_prediction,
)

MASK_COLOR = (34, 139, 34)  # green
NO_MASK_COLOR = (200, 40, 40)  # red

st.set_page_config(page_title=PROJECT_NAME, page_icon="😷", layout="centered")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. Upload a JPG or PNG photo of **one face**.\n"
        "2. The photo is converted to RGB and resized exactly like in training.\n"
        "3. The CNN returns a *With Mask* score between 0 and 1.\n"
        "4. The predicted class and its confidence are shown."
    )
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


def annotate_prediction(picture, label, confidence, wearing_mask):
    """Draw the result on the original photo without lowering its resolution."""
    color = MASK_COLOR if wearing_mask else NO_MASK_COLOR

    # Border and banner grow with the photo so they look the same at any size.
    short_side = min(picture.size)
    border = max(4, round(short_side * 0.015))
    framed = ImageOps.expand(picture, border=border, fill=color)

    banner_height = max(40, round(short_side * 0.09))
    canvas = Image.new("RGB", (framed.width, framed.height + banner_height), color)
    canvas.paste(framed, (0, 0))
    draw = ImageDraw.Draw(canvas)

    text = f"{label}  •  {confidence:.1%}"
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


# ---------- Checks and upload ----------
if not MODEL_PATH.is_file():
    st.info("Run the training notebook through step 9 to create models/face_mask_cnn.keras.")
    st.stop()

uploaded_image = st.file_uploader("Face photo", type=["jpg", "jpeg", "png"])
if uploaded_image is None:
    st.caption("Waiting for a photo…")
    st.stop()

# Use the same RGB conversion and image size as the training notebook.
try:
    image = resize_image(decode_rgb(uploaded_image.getvalue()))
    original = open_original(uploaded_image.getvalue())
except (tf.errors.InvalidArgumentError, OSError):
    st.error("The image could not be read. Try another JPG or PNG file.")
    st.stop()

try:
    # The file timestamp changes the cache key when a new model is saved.
    classifier = load_classifier(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except (OSError, ValueError, TypeError):
    st.error("The saved classifier could not be loaded. Rerun step 9 in the notebook.")
    st.stop()

# ---------- Prediction ----------
with st.spinner("Classifying the image…"):
    # Convert one image into a batch of one. The model normalizes it internally.
    batch = image[tf.newaxis, ...]
    mask_score = float(classifier(batch, training=False).numpy()[0, 0])

if not math.isfinite(mask_score) or not 0 <= mask_score <= 1:
    st.error("The classifier returned an invalid score. Save a newly trained model and retry.")
    st.stop()

# The sigmoid returns the With Mask score. The helper selects its class.
label, confidence = score_to_prediction(mask_score)
wearing_mask = is_mask_label(label)

# ---------- Uploaded photo vs predicted photo ----------
st.divider()
left_col, right_col = st.columns(2, gap="large")

with left_col:
    st.subheader("📤 Uploaded photo")
    st.image(original, caption=f"{uploaded_image.name} ({original.width} × {original.height})")

with right_col:
    st.subheader("🧠 Predicted photo")
    annotated = annotate_prediction(original, label, confidence, wearing_mask)
    st.image(annotated, caption="Original photo with the model's prediction")
    st.download_button(
        "Download predicted photo",
        data=to_png_bytes(annotated),
        file_name="prediction.png",
        mime="image/png",
    )

# ---------- Result summary ----------
st.divider()
if wearing_mask:
    st.success(f"✅ **{label}** — the person appears to be wearing a mask.")
else:
    st.error(f"⚠️ **{label}** — the person does not appear to be wearing a mask.")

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
    height, width = int(image.shape[0]), int(image.shape[1])
    st.caption(f"Model input size: {width} × {height} pixels, RGB.")
    cnn_view = Image.fromarray(np.clip(image.numpy(), 0, 255).astype(np.uint8))
    st.image(cnn_view, caption="Resized image the CNN actually classified", width=192)