import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="🐾 AI Animal Classifier",
    page_icon="🐶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Custom CSS for background and headers
# -----------------------------
st.markdown(
    """
    <style>
    body {
        background: linear-gradient(to right, #a8edea, #fed6e3);
    }
    .stApp {
        background: linear-gradient(to right, #a8edea, #fed6e3);
    }
    h1 {
        color: #4b0082;
        text-align: center;
    }
    .feature-box {
        background-color: #ffffffcc;
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Load model
# -----------------------------
if os.path.exists("animal_classifier.h5"):
    model = load_model("animal_classifier.h5")
else:
    st.error("Model file 'animal_classifier.h5' not found!")
    st.stop()

# -----------------------------
# Load class labels JSON
# -----------------------------
labels_path = "class_labels.json"
if os.path.exists(labels_path):
    with open(labels_path) as f:
        class_labels = json.load(f)
else:
    st.error("class_labels.json not found! Please add the file.")
    st.stop()

# -----------------------------
# Load animal features JSON
# -----------------------------
json_path = "animal.json"
if os.path.exists(json_path):
    with open(json_path) as f:
        animal_features = json.load(f)
else:
    st.error("animal.json not found! Please add the file.")
    st.stop()

# -----------------------------
# UI
# -----------------------------
st.title("🐾 AI Animal Classifier")
st.write("Upload an image of an animal to know its species, family, and key features.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    # Save temporarily
    if not os.path.exists("test_images"):
        os.makedirs("test_images")
    img_path = os.path.join("test_images", uploaded_file.name)
    with open(img_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Display uploaded image
    st.image(img_path, caption="Uploaded Image", use_column_width=True)
    
    # Preprocess image
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict
    pred = model.predict(img_array)
    pred_class_index = str(np.argmax(pred, axis=1)[0])  # convert to string for JSON key
    species = class_labels[pred_class_index]
    
    # Family & features
    family = animal_features[species]["family"]
    features = animal_features[species]["features"]
    
    # -----------------------------
    # Styled output
    # -----------------------------
    st.markdown(f"<h2 style='color:#ff4500;'>Species: {species.title()}</h2>", unsafe_allow_html=True)
    st.markdown(f"<h3 style='color:#008b8b;'>Family: {family}</h3>", unsafe_allow_html=True)
    
    st.markdown("<h4 style='color:#4b0082;'>Key Identifying Features:</h4>", unsafe_allow_html=True)
    for feat in features:
        st.markdown(f"<div class='feature-box'>- {feat}</div>", unsafe_allow_html=True)
