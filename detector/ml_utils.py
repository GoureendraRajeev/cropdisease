import os
import tensorflow as tf
import numpy as np
from PIL import Image
from django.conf import settings

# Load the model once when the module is imported
MODEL_PATH = os.path.join(settings.BASE_DIR, 'ml_models', 'leaf_disease_model.keras')

# Dictionary mapping classes to treatments based on the dataset structure
DISEASE_INFO = {
    0: {"name": "Apple Scab", "recommendation": "Remove and destroy fallen leaves. Apply fungicides like Captan or Mancozeb early in the season."},
    1: {"name": "Apple Black Rot", "recommendation": "Prune out dead or diseased branches. Apply fungicide starting at bud break."},
    2: {"name": "Apple Cedar Rust", "recommendation": "Remove nearby cedar trees if possible. Apply protective fungicide sprays from pink bud through first cover."},
    3: {"name": "Apple Healthy", "recommendation": "Crop is healthy. Maintain proper watering and nutrition."},
    4: {"name": "Corn Cercospora Leaf Spot (Gray Leaf Spot)", "recommendation": "Plant resistant hybrids and use crop rotation. Apply foliar fungicides if severe."},
    5: {"name": "Corn Common Rust", "recommendation": "Apply foliar fungicides. Ensure proper spacing to improve air circulation."}
}

try:
    if os.path.exists(MODEL_PATH):
        print(f"Loading AI model from {MODEL_PATH}...")
        model = tf.keras.models.load_model(MODEL_PATH)
    else:
        print(f"Model not found at {MODEL_PATH}. Prediction will be unavailable until a model is provided or generated.")
        model = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None


def predict_image(image_file):
    if model is None:
        return "Model not loaded", 0.0, "The AI model file is missing or failed to load. Please run training or create a dummy model."
    
    try:
        # Preprocess the image
        img = Image.open(image_file)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img = img.resize((224, 224))
        
        # Convert to numpy array and scale
        img_array = np.array(img) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = model.predict(img_array)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx]) * 100
        
        # Get labels and recommendations
        info = DISEASE_INFO.get(predicted_class_idx, {"name": "Unknown", "recommendation": "No recommendation available"})
        
        return info["name"], confidence, info["recommendation"]
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return "Error Processing Image", 0.0, str(e)
