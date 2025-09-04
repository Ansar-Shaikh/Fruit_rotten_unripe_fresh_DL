import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import plotly.express as px

# ------------------------------
# Load Model
# ------------------------------
MODEL_PATH = "finetuning_fruit_rotten.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# ------------------------------
# Load Class Names Dynamically
# ------------------------------
DATASET_PATH = "dataset/test"  # change if needed
class_names = sorted(os.listdir(DATASET_PATH))

# ------------------------------
# Streamlit Page Config
# ------------------------------
st.set_page_config(page_title="🍎🍌🍊 Fruit Freshness Detector", layout="wide")

# Custom CSS
st.markdown(
    """
    <style>
    .result-card {
        padding: 20px;
        border-radius: 15px;
        background-color: #f9f9f9;
        box-shadow: 2px 2px 12px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
    }
    .predicted {
        font-size: 28px;
        font-weight: bold;
        color: #2E86C1;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------
# Sidebar Info
# ------------------------------
st.sidebar.title("📊 Model Info")
st.sidebar.write(f"**Model File:** `{MODEL_PATH}`")
st.sidebar.write(f"**Classes Detected:** {len(class_names)}")
st.sidebar.write(f"**Class Names:** {', '.join(class_names)}")

# ------------------------------
# Title
# ------------------------------
st.title("🍎🍌🍊 Fruit Freshness Detector")
st.write("Upload a fruit image, and I will predict whether it is **Fresh, Rotten, or Unripe**!")

# ------------------------------
# File Uploader
# ------------------------------
uploaded_file = st.file_uploader("📤 Upload a fruit image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show Uploaded Image
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="📷 Uploaded Image", use_column_width=True)

    # Preprocess
    img_size = (128, 128)  # must match training size
    img = image.resize(img_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)
    predicted_class = class_names[predicted_index]
    confidence = np.max(predictions) * 100

    # Result Card
    with col2:
        st.markdown(
            f"""
            <div class="result-card">
                <p class="predicted">✅ {predicted_class}</p>
                <p>Confidence: {confidence:.2f}%</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Probability Chart
    st.subheader("🔎 Class Probability Distribution")
    prob_dict = {class_names[i]: float(predictions[0][i]) for i in range(len(class_names))}
    fig = px.bar(
        x=list(prob_dict.keys()),
        y=list(prob_dict.values()),
        color=list(prob_dict.keys()),
        labels={"x": "Class", "y": "Probability"},
        title="Prediction Confidence by Class"
    )
    st.plotly_chart(fig, use_container_width=True)
