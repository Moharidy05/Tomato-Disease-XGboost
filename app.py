import streamlit as st
import joblib
import cv2
import numpy as np
from PIL import Image

# load the model and encoder
# ensure these files are in the same github folder as app.py
model = joblib.load('tomato_xgboost_model.pkl')
encoder = joblib.load('label_encoder.pkl')

# constants for feature extraction
channels, bins, ranges = [0, 1, 2], [8, 8, 8], [0, 256, 0, 256, 0, 256]

st.set_page_config(page_title="tomato disease detector", layout="centered")

st.title("🍅 tomato leaf disease detector")
st.write("upload a photo of a tomato leaf to identify potential diseases using xgboost.")

# image uploader
file = st.file_uploader("upload leaf image", type=["jpg", "jpeg", "png"])

if file:
    # display the image
    img = Image.open(file)
    st.image(img, caption="uploaded image", use_container_width=True)
    
    if st.button("predict status"):
        # convert pil image to numpy array (rgb)
        img_arr = np.array(img.convert('RGB'))
        
        # extraction logic
        hist = cv2.calcHist([img_arr], channels, None, bins, ranges)
        cv2.normalize(hist, hist)
        feat = hist.flatten().reshape(1, -1)
        
        # model prediction
        idx = model.predict(feat)
        res = encoder.inverse_transform(idx)[0]
        
        # display result
        if res == "healthy":
            st.success("result: healthy leaf")
        else:
            st.error(f"disease detected: {res.replace('_', ' ')}")

st.divider()
st.info("this model uses 3d color histograms and xgboost for lightweight classification.")