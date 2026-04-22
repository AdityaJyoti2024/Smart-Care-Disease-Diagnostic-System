import os
import tensorflow as tf
from backend.config import DIABETES_MODEL_PATH, SKIN_MODEL_PATH

original_init = tf.keras.layers.InputLayer.__init__
def new_init(self, **kwargs):
    kwargs.pop("batch_shape", None)
    kwargs.pop("optional", None)
    original_init(self, **kwargs)
tf.keras.layers.InputLayer.__init__ = new_init

try:
    print("Loading models...")
    d_model = tf.keras.models.load_model(DIABETES_MODEL_PATH)
    print("Diabetes model loaded successfully.")
    s_model = tf.keras.models.load_model(SKIN_MODEL_PATH)
    print("Skin model loaded successfully.")
except Exception as e:
    print(f"Error: {e}")
