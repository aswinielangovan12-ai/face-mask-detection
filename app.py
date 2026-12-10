"""Upload one face image and classify it with the trained CNN."""

import math

import streamlit as st
import tensorflow as tf

from mask_images import (
    MODEL_PATH,
    PROJECT_NAME,
    decode_rgb,
    resize_image,
    score_to_prediction,
)

st.set_page_config(page_title=PROJECT_NAME)
st.title(PROJECT_NAME)
st.write("Upload a clear photo of one face to check whether the person is wearing a mask.")


@st.cache_resource(max_entries=1)
def load_classifier(model_path, model_revision):
    """Reuse the model until the saved file changes."""
    # Prediction only needs the model architecture and learned weights.
    return tf.keras.models.load_model(model_path, compile=False)


if not MODEL_PATH.is_file():
    st.info("Run the training notebook through step 9 to create models/face_mask_cnn.keras.")
    st.stop()

uploaded_image = st.file_uploader("Face photo", type=["jpg", "jpeg", "png"])
if uploaded_image is None:
    st.stop()

# Use the same RGB conversion and image size as the training notebook.
try:
    image = resize_image(decode_rgb(uploaded_image.getvalue()))
except tf.errors.InvalidArgumentError:
    st.error("The image could not be read. Try another JPG or PNG file.")
    st.stop()

st.image(image.numpy() / 255.0, caption="Image prepared for the CNN", width=192, clamp=True)

try:
    # The file timestamp changes the cache key when a new model is saved.
    classifier = load_classifier(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except (OSError, ValueError, TypeError):
    st.error("The saved classifier could not be loaded. Rerun step 9 in the notebook.")
    st.stop()

with st.spinner("Classifying the image…"):
    # Convert one image into a batch of one. The model normalizes it internally.
    batch = image[tf.newaxis, ...]
    mask_score = float(classifier(batch, training=False).numpy()[0, 0])
    

if not math.isfinite(mask_score) or not 0 <= mask_score <= 1:
    st.error("The classifier returned an invalid score. Save a newly trained model and retry.")
    st.stop()

# The sigmoid returns the With Mask score. The helper selects its class.
label, confidence = score_to_prediction(mask_score)
st.metric("Prediction", label)
st.write(f"**Confidence:** {confidence:.1%}")
st.caption("Confidence is the model's score for its predicted class.")

