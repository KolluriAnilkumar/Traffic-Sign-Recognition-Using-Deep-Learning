import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# ----------------------------
# Load Trained Model
# ----------------------------
model = tf.keras.models.load_model("saved_model/traffic_sign_model.h5")

# ----------------------------
# Traffic Sign Names
# ----------------------------
class_names = {
    0: "Speed Limit 20 km/h",
    1: "Speed Limit 30 km/h",
    2: "Speed Limit 50 km/h",
    3: "Speed Limit 60 km/h",
    4: "Speed Limit 70 km/h",
    5: "Speed Limit 80 km/h",
    6: "End of Speed Limit 80 km/h",
    7: "Speed Limit 100 km/h",
    8: "Speed Limit 120 km/h",
    9: "No Passing",
    10: "No Passing for Vehicles Over 3.5 Tons",
    11: "Right-of-Way at Intersection",
    12: "Priority Road",
    13: "Yield",
    14: "Stop",
    15: "No Vehicles",
    16: "Vehicles Over 3.5 Tons Prohibited",
    17: "No Entry",
    18: "General Caution",
    19: "Dangerous Curve Left",
    20: "Dangerous Curve Right",
    21: "Double Curve",
    22: "Bumpy Road",
    23: "Slippery Road",
    24: "Road Narrows on the Right",
    25: "Road Work",
    26: "Traffic Signals",
    27: "Pedestrians",
    28: "Children Crossing",
    29: "Bicycles Crossing",
    30: "Beware of Ice or Snow",
    31: "Wild Animals Crossing",
    32: "End of All Speed and Passing Limits",
    33: "Turn Right Ahead",
    34: "Turn Left Ahead",
    35: "Ahead Only",
    36: "Go Straight or Right",
    37: "Go Straight or Left",
    38: "Keep Right",
    39: "Keep Left",
    40: "Roundabout Mandatory",
    41: "End of No Passing",
    42: "End of No Passing by Vehicles Over 3.5 Tons"
}

# ----------------------------
# Page Settings
# ----------------------------
st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="centered"
)

st.title("🚦 Traffic Sign Recognition System")
st.subheader("Deep Learning Based German Traffic Sign Recognition")

st.write(
    "Upload a traffic sign image. The trained CNN model will identify the traffic sign."
)

st.divider()

# ----------------------------
# Upload Image
# ----------------------------
uploaded_file = st.file_uploader(
    "Upload Traffic Sign Image",
    type=["jpg", "jpeg", "png"]
)

# ----------------------------
# Prediction
# ----------------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = np.array(image)

    img = cv2.resize(img, (32, 32))

    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    class_id = int(np.argmax(prediction))

    confidence = float(np.max(prediction) * 100)

    sign_name = class_names[class_id]

    st.success(f"✅ Predicted Traffic Sign: {sign_name}")

    st.info(f"📌 Class ID: {class_id}")

    st.write(f"### Confidence: {confidence:.2f}%")

    st.progress(min(int(confidence), 100))

    if confidence >= 90:
        st.success("Prediction Confidence: Excellent")
    elif confidence >= 70:
        st.warning("Prediction Confidence: Good")
    else:
        st.error("Prediction Confidence: Low")

# ----------------------------
# About Project
# ----------------------------
st.divider()

st.header("📖 About Project")

st.write("""
This project recognizes German Traffic Signs using a Convolutional Neural Network (CNN).

### Features
- Detects 43 traffic sign classes
- Uses Deep Learning (CNN)
- Built with TensorFlow and Keras
- Interactive web interface using Streamlit

### Technologies Used
- Python
- TensorFlow
- OpenCV
- NumPy
- Streamlit
- Pillow

### Dataset
German Traffic Sign Recognition Benchmark (GTSRB)
""")

st.divider()

st.caption("Developed using Deep Learning and Streamlit")