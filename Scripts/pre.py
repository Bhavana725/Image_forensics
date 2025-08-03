import os
import numpy as np
from PIL import Image, UnidentifiedImageError  # To handle corrupted images
import pandas as pd
import gc  # For garbage collection

# Directories
original_images_dir = r"D:\DL\dataset\Dresden_Exp"  # Path to main dataset directory with subfolders
preprocessed_dataset_dir = r"D:\new\14k_pre"  # Path to save preprocessed images

# Create directory for preprocessed images if it doesn't exist
if not os.path.exists(preprocessed_dataset_dir):
    os.makedirs(preprocessed_dataset_dir)

# List to store preprocessed image paths and class labels (0 for original images)
image_data = []

# Set target resolution for the images (diminishing the resolution)
target_resolution = (100, 100)  # Set to 100x100 or any other lower resolution

# Add a counter for batch processing and progress tracking
batch_size = 500  # Process in batches of 500
image_count = 0

# Walk through all subdirectories and files in the original dataset directory
for root, dirs, files in os.walk(original_images_dir):
    for idx, file in enumerate(files):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):  # Support different image formats
            try:
                # Full path of the image
                image_path = os.path.join(root, file)

                # Open the image and preprocess it
                image = Image.open(image_path)
                image = image.resize(target_resolution)  # Resize to target resolution (e.g., 100x100)
                image = np.array(image) / 255.0  # Normalize the image

                # Save preprocessed image to the preprocessed dataset folder
                preprocessed_image_name = f"preprocessed_{idx}.png"
                preprocessed_image_path = os.path.join(preprocessed_dataset_dir, preprocessed_image_name)
                Image.fromarray((image * 255).astype(np.uint8)).save(preprocessed_image_path)

                # Append the preprocessed image path and its class label (0 for original)
                image_data.append([preprocessed_image_path, 0])

                image_count += 1

                # Every batch_size images, save progress and clear memory
                if image_count % batch_size == 0:
                    print(f"Processed {image_count} images, saving progress...")
                    df = pd.DataFrame(image_data, columns=['image_path', 'class'])
                    excel_file_path = r"D:\new\image_labels.xlsx"
                    df.to_excel(excel_file_path, index=False)
                    image_data.clear()  # Clear the list to free memory
                    gc.collect()  # Garbage collect to free memory

            except UnidentifiedImageError:
                print(f"Error processing image: {file} (skipping)")
                continue
            except Exception as e:
                print(f"Unexpected error with image {file}: {e}")
                continue

# Final save for any remaining images
if image_data:
    df = pd.DataFrame(image_data, columns=['image_path', 'class'])
    excel_file_path = r"D:\new\image_labels.xlsx"
    df.to_excel(excel_file_path, index=False)

# Output message indicating successful completion
print(f"Preprocessing complete. Preprocessed dataset saved to: {preprocessed_dataset_dir}")
print(f"Image paths and class labels saved to: {excel_file_path}")
