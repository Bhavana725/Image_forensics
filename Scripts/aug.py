import os
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

# Paths to the train dataset and directories
train_image_dir = r"D:\new\hope\combined_train"
train_label_file = r"D:\new\hope\combined_train.xlsx"
augmented_image_dir = r"D:\new\hope\augmented_train"  # Directory for augmented images
final_combined_dir = r"D:\new\hope\aug_all_train"  # Combined folder for original and augmented images
augmented_label_file = r"D:\new\hope\final_train.xlsx"  # Final labels file

# Create directories if they don't exist
os.makedirs(augmented_image_dir, exist_ok=True)
os.makedirs(final_combined_dir, exist_ok=True)

# Load the original training labels
train_label_df = pd.read_excel(train_label_file)

# Ensure the class column values are strings
train_label_df['class'] = train_label_df['class'].astype(str)

# Print number of instances in each class before augmentation
print("Class distribution before augmentation:")
print(train_label_df['class'].value_counts())

# ImageDataGenerator for augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.8, 1.2]
)

# List to store augmented data
augmented_data = []

# List of accepted image formats
accepted_formats = ('.jpg', '.jpeg', '.png', '.bmp')

# Augment images and save them
for index, row in train_label_df.iterrows():
    image_path = row['image_path']
    class_label = row['class']

    if image_path.lower().endswith(accepted_formats) and os.path.exists(image_path):
        try:
            img = load_img(image_path)
            img_array = img_to_array(img)
            img_array = img_array.reshape((1,) + img_array.shape)  # Reshape for generator

            # Save original image to the final_combined_dir
            filename = os.path.basename(image_path)
            destination = os.path.join(final_combined_dir, filename)
            os.system(f'copy "{image_path}" "{destination}"')

            # Generate and save one augmented image
            for batch in datagen.flow(img_array, batch_size=1, save_to_dir=augmented_image_dir,
                                      save_prefix=f'aug_{os.path.splitext(filename)[0]}',
                                      save_format='jpg'):
                augmented_image_name = f"aug_{os.path.splitext(filename)[0]}.jpg"
                augmented_image_path = os.path.join(augmented_image_dir, augmented_image_name)

                # Append the augmented image path and class label
                augmented_data.append({'image_path': augmented_image_path, 'class': class_label})

                break  # Only create one augmented image per original

        except Exception as e:
            print(f"Error processing image {image_path}: {e}")

# Convert augmented data to a DataFrame
augmented_df = pd.DataFrame(augmented_data)

# Print how many augmented instances are generated for each class
print("\nNumber of augmented images generated for each class:")
print(augmented_df['class'].value_counts())

# Combine original and augmented data into one DataFrame
combined_data = pd.concat([train_label_df, augmented_df])

# Move augmented images to final_combined_dir
for index, row in augmented_df.iterrows():
    augmented_image = row['image_path']
    if os.path.exists(augmented_image):
        filename = os.path.basename(augmented_image)
        destination = os.path.join(final_combined_dir, filename)
        os.system(f'copy "{augmented_image}" "{destination}"')

# Save the combined labels to an Excel file
combined_data.to_excel(augmented_label_file, index=False)

# Print final class distribution
print("\nClass distribution after augmentation:")
print(combined_data['class'].value_counts())

# Print the number of images saved in the new folders
num_original_images = len(train_label_df)
num_augmented_images = len(augmented_df)
num_final_combined_images = len(os.listdir(final_combined_dir))
num_augmented_test_images = len(os.listdir(augmented_image_dir))

print(f"\nNumber of original images saved in final_combined_dir: {num_original_images}")
print(f"Number of augmented images saved in augmented_image_dir: {num_augmented_images}")
print(f"Total images in final_combined_dir: {num_final_combined_images}")
print(f"Total images in augmented_image_dir: {num_augmented_test_images}")

print(f"\nAugmentation complete. Combined images saved to: {final_combined_dir}")
print(f"Labels saved to: {augmented_label_file}")
