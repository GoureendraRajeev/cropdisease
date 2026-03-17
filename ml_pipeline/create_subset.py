import os
import shutil
import random

# 👉 CHANGE THIS TO THE PATH WHERE YOU EXTRACTED THE 35,000 IMAGES
ORIGINAL_DATASET_DIR = r"C:\path\to\your\downloaded\dataset"

# This is the new smaller folder that will be created inside our project
SUBSET_DIR = r"C:\Users\goure\OneDrive\Desktop\eyproject\cropdisease\dataset_subset"

# These are the 9 classes we are keeping
CLASSES_TO_KEEP = [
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

# We will randomly pick 150 images per disease so training is fast!
MAX_IMAGES_PER_CLASS = 150

def create_subset():
    if not os.path.exists(ORIGINAL_DATASET_DIR):
        print(f"❌ ERROR: Original dataset not found at '{ORIGINAL_DATASET_DIR}'")
        print("Please edit this script (create_subset.py) and change ORIGINAL_DATASET_DIR to your real downloaded folder path.")
        return

    print("Creating a smaller, faster dataset...")
    os.makedirs(SUBSET_DIR, exist_ok=True)
    
    total_copied = 0
    for class_name in CLASSES_TO_KEEP:
        source_dir = os.path.join(ORIGINAL_DATASET_DIR, class_name)
        dest_dir = os.path.join(SUBSET_DIR, class_name)
        
        if not os.path.exists(source_dir):
            print(f"⚠️ Warning: Could not find folder '{class_name}' in the original dataset.")
            continue
            
        os.makedirs(dest_dir, exist_ok=True)
        
        # Get all image files
        all_images = [f for f in os.listdir(source_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Randomly select a subset
        random.shuffle(all_images)
        selected_images = all_images[:MAX_IMAGES_PER_CLASS]
        
        # Copy the selected images over
        for img in selected_images:
            src_path = os.path.join(source_dir, img)
            dst_path = os.path.join(dest_dir, img)
            if not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)
            
        print(f"✔ Copied {len(selected_images)} images for {class_name}")
        total_copied += len(selected_images)
        
    print(f"\n🎉 Success! Created a compact dataset of {total_copied} total images.")
    print(f"Saved to: {SUBSET_DIR}")
    print("\nYou can now run training using: python ml_pipeline/train_model.py")

if __name__ == "__main__":
    create_subset()
