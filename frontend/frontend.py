# frontend/app.py
import streamlit as st

import requests
import base64
from PIL import Image
from io import BytesIO


# Backend URL
BACKEND_URL = "http://127.0.0.1:8000/detect"

# Streamlit page setup
st.set_page_config(page_title="Object Detection App", layout="centered")

# Custom background image using CSS
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url('https://gifdb.com/images/high/relaxed-mood-color-gradient-gyxdnf89isfnnjhn.gif');
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}
.main > div {
    background-color: rgba(255,255,255,0.8);
    padding: 25px;
    border-radius: 15px;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# App title
st.title(" Object Detection App")
st.write("Upload an image, and this app will detect and label all objects in it .")

# Upload section
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.3, 0.05)

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Detect Objects"):
        with st.spinner("Detecting objects..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            params = {"threshold": threshold}
            response = requests.post(BACKEND_URL, files=files, params=params)

        if response.status_code == 200:
            data = response.json()
            detections = data.get("detections", [])
            img_base64 = data.get("image_base64", "")

            if img_base64:
                img_data = base64.b64decode(img_base64)
                labeled_image = Image.open(BytesIO(img_data))
                st.image(labeled_image, caption="Detected Objects", use_column_width=True)

                st.download_button(
                    "Download Labeled Image",
                    data=img_data,
                    file_name="labeled_image.png",
                    mime="image/png",
                )

            st.subheader("Detected Objects")
            if detections:
                for det in detections:
                    st.markdown(f"**{det['label']}** — Confidence: {det['score']:.2f}")
            else:
                st.info("No objects detected above the confidence threshold.")
        else:
            st.error(f"Error: {response.text}")
                            