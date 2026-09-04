import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras.layers import DepthwiseConv2D

# Fix Keras 3 deserialization bug for Teachable Machine models
class CustomDepthwiseConv2D(DepthwiseConv2D):
    def __init__(self, *args, **kwargs):
        kwargs.pop("groups", None)
        super().__init__(*args, **kwargs)

st.set_page_config(page_title="RetinaScan AI", layout="centered")

st.markdown("<h2 style='text-align: center;'>RetinaScan: Edge AI Triage</h2>", unsafe_allow_html=True)
st.caption("Upload a retinal fundus photograph to classify diabetic retinopathy risk.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "keras_model.h5",
        compile=False,
        custom_objects={"DepthwiseConv2D": CustomDepthwiseConv2D}
    )

model = load_model()

with open("labels.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Fundus Image", use_container_width=True)

    with st.spinner("Analyzing microvascular features..."):
        size = (224, 224)
        processed_img = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
        img_array = np.asarray(processed_img, dtype=np.float32)
        normalized_img_array = (img_array / 127.5) - 1.0
       
        data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
        data[0] = normalized_img_array

        prediction = model.predict(data)[0]
        idx = np.argmax(prediction)
        confidence = prediction[idx] * 100
        result_label = class_names[idx]

    st.markdown("---")
   
    if "Referable" in result_label:
        st.error(f"🚨 **REFERRAL MANDATED** — {result_label}")
        st.write(f"Confidence: **{confidence:.1f}%**")
        st.warning("⚠️ High risk of vision-threatening microvascular lesions (Moderate/Severe NPDR or PDR). Immediate specialist evaluation required.")
    else:
        st.success(f"✅ **HEALTHY / NON-REFERABLE** — {result_label}")
        st.write(f"Confidence: **{confidence:.1f}%**")
        st.info("No vision-threatening microaneurysms or hard exudates detected. Routine annual screening advised.")