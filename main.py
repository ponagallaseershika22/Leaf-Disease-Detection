import streamlit as st
import tensorflow as tf
import numpy as np
import base64

# Function to set background image
def set_background(image_file):
    with open(image_file, "rb") as image:
        base64_image = base64.b64encode(image.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("https://res.cloudinary.com/dqvzpjguv/image/upload/v1722447265/g6canmt3p6gufrh81fm7.jpg");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Tensorflow Model Prediction
def model_prediction(test_image):
    model = tf.keras.models.load_model("trained_plant_disease_model.keras")
    image = tf.keras.preprocessing.image.load_img(test_image, target_size=(128, 128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])  # Convert single image to batch
    predictions = model.predict(input_arr)
    return np.argmax(predictions)  # Return index of max element

# Dictionary to hold disease solutions
disease_solutions = {
    'Apple___Apple_scab': 'Use fungicides and remove infected leaves.',
    'Apple___Black_rot': 'Prune infected branches and apply fungicides.',
    'Apple___Cedar_apple_rust': 'Use fungicide sprays and remove nearby cedar trees.',
    'Apple___healthy': 'Your plant is healthy!',
    'Blueberry___healthy': 'Your plant is healthy!',
    'Cherry_(including_sour)___Powdery_mildew': 'Apply fungicides and prune affected branches.',
    'Cherry_(including_sour)___healthy': 'Your plant is healthy!',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'Apply fungicides and rotate crops.',
    'Corn_(maize)___Common_rust_': 'Use resistant varieties and apply fungicides if needed.',
    'Corn_(maize)___Northern_Leaf_Blight': 'Use resistant varieties and apply fungicides.',
    'Corn_(maize)___healthy': 'Your plant is healthy!',
    'Grape___Black_rot': 'Use fungicides and remove infected grapes.',
    'Grape___Esca_(Black_Measles)': 'Prune infected vines and use fungicides.',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'Use fungicides and improve air circulation.',
    'Grape___healthy': 'Your plant is healthy!',
    'Orange___Haunglongbing_(Citrus_greening)': 'Remove infected trees and control the psyllid vector.',
    'Peach___Bacterial_spot': 'Use resistant varieties and apply copper-based sprays.',
    'Peach___healthy': 'Your plant is healthy!',
    'Pepper,_bell___Bacterial_spot': 'Apply copper sprays and avoid overhead watering.',
    'Pepper,_bell___healthy': 'Your plant is healthy!',
    'Potato___Early_blight': 'Use fungicides and rotate crops.',
    'Potato___Late_blight': 'Use fungicides and plant resistant varieties.',
    'Potato___healthy': 'Your plant is healthy!',
    'Raspberry___healthy': 'Your plant is healthy!',
    'Soybean___healthy': 'Your plant is healthy!',
    'Squash___Powdery_mildew': 'Apply fungicides and ensure proper air circulation.',
    'Strawberry___Leaf_scorch': 'Remove infected leaves and use fungicides.',
    'Strawberry___healthy': 'Your plant is healthy!',
    'Tomato___Bacterial_spot': 'Apply copper-based sprays and avoid overhead irrigation.',
    'Tomato___Early_blight': 'Use fungicides and remove affected leaves.',
    'Tomato___Late_blight': 'Use fungicides and remove infected plants.',
    'Tomato___Leaf_Mold': 'Prune affected leaves and improve air circulation.',
    'Tomato___Septoria_leaf_spot': 'Apply fungicides and remove affected leaves.',
    'Tomato___Spider_mites Two-spotted_spider_mite': 'Use miticides and promote beneficial insects.',
    'Tomato___Target_Spot': 'Use fungicides and remove infected leaves.',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Control whiteflies and remove infected plants.',
    'Tomato___Tomato_mosaic_virus': 'Use virus-free seeds and control insect vectors.',
    'Tomato___healthy': 'Your plant is healthy!'
}

# Sidebar
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Mode", ["Disease Recognition"])

if app_mode == "Disease Recognition":
    st.header("Disease Recognition")
    set_background("home_page.jpeg")
    
    test_image = st.file_uploader("Choose an Image:")
    
    if test_image is not None:
        if st.button("Show Image"):
            st.image(test_image, use_column_width=True)
        
        if st.button("Predict"):
            st.balloons()
            st.write("Our Prediction")
            result_index = model_prediction(test_image)
            # Reading Labels
            class_name = [
                'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
                'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 
                'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 
                'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
                'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 
                'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 
                'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 
                'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 
                'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 
                'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
            ]
            disease = class_name[result_index]
            st.success(f"Model is predicting it's a {disease}")
            st.write("Recommended Solution:")
            st.info(disease_solutions[disease])
