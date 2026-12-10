"""Image and label settings shared by the notebook and the Streamlit app."""

from pathlib import Path

import tensorflow as tf

PROJECT_NAME = "Face Mask Detection"
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "face_mask_cnn.keras"
# 128 × 128 keeps more detail around the mouth and nose than 96 × 96.
IMAGE_SHAPE = (128, 128, 3)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
# Positions are the numeric labels. Keep the folder and display orders aligned.
CLASS_FOLDERS = ("without_mask", "with_mask")
CLASS_LABELS = ("Without Mask", "With Mask")
# Below this confidence the app warns that the prediction is uncertain.
UNCERTAIN_BELOW = 0.75


def decode_rgb(contents):
    """Decode encoded image bytes into three RGB channels."""
    image = tf.io.decode_image(contents, channels=3, expand_animations=False)
    # The original height and width vary, but the channel count is fixed.
    return tf.ensure_shape(image, (None, None, 3))


def resize_image(image):
    """Resize with bilinear interpolation and keep pixels on the 0–255 scale."""
    return tf.image.resize(image, IMAGE_SHAPE[:2], method="bilinear", antialias=True)


def score_to_prediction(mask_score):
    """Return the label and score of the selected class."""
    # A single sigmoid gives P(With Mask). The other class gets 1 - score.
    if mask_score > 0.5:
        return CLASS_LABELS[1], mask_score
    return CLASS_LABELS[0], 1.0 - mask_score