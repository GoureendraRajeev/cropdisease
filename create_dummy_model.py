from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import MobileNetV2
import os

MODEL_SAVE_PATH = "ml_models/leaf_disease_model.keras"

# Standard dummy classes for initial testing
CLASSES = [
    "Apple___Black_rot",
    "Apple___healthy",
    "Corn___Common_rust",
    "Corn___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___healthy"
]

def create_dummy():
    print("Creating a dummy MobileNetV2 model for testing the inference pipeline...")
    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None) # No weights to avoid large downloads
    
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dropout(0.2),
        Dense(len(CLASSES), activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"Dummy model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    # Ensure this runs from the Django root directory
    create_dummy()
