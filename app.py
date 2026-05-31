import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Load model
model = tf.keras.models.load_model("pneumonia_detection_model.h5")

st.title("Pneumonia Detection using CNN")

uploaded_file = st.file_uploader("Upload Chest X-ray Image")

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)

    image = image.resize((150,150))
    image = np.array(image)/255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)

    if prediction[0][0] > 0.5:
        st.error("Pneumonia Detected")
    else:
        st.success("Normal")