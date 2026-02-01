import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

# --- Load the trained model ---
# This is where you specify which .h5 file to use
model = tf.keras.models.load_model('mobilenetv2_final_fish.h5')

# --- Define class names (This must match the order from your training script) ---
class_names = [
    'animal fish',
    'animal fish bass',
    'fish sea_food black_sea_sprat',
    'fish sea_food gilt_head_bream',
    'fish sea_food hourse_mackerel',
    'fish sea_food red_mullet',
    'fish sea_food red_sea_bream',
    'fish sea_food sea_bass',
    'fish sea_food shrimp',
    'fish sea_food striped_red_mullet',
    'fish sea_food trout'
]

# --- Streamlit App UI ---
st.title("Fish Image Classification")
st.write("Upload an image of a fish, and I'll tell you what kind it is!")

uploaded_file = st.file_uploader("Choose a fish image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)

    # Preprocess the image for the model
    # Note: You must resize to 224x224 and normalize the same way as during training
    image = image.resize((224, 224))
    image_array = np.array(image)
    image_array = image_array / 255.0  # Normalize to [0, 1]
    image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension

    # Make prediction
    predictions = model.predict(image_array)
    predicted_class_index = np.argmax(predictions[0])
    predicted_class_name = class_names[predicted_class_index]
    confidence = np.max(predictions[0]) * 100

    # Display the result
    st.success(f"Prediction: **{predicted_class_name}**")
    st.info(f"Confidence: **{confidence:.2f}%**")
