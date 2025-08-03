import os
import shutil

# Paths to the source folders
source_folders = [
  r"D:\new\hope\augmented_train",
r"D:\new\hope\final_train_combined"
]

# Path to the destination folder
destination_folder = r"D:\new\hope\aug_train"

# Create the destination folder if it doesn't exist
if not os.path.exists(destination_folder):
    os.makedirs(destination_folder)

# Iterate through each source folder
for folder in source_folders:
    for filename in os.listdir(folder):
        # Construct full file path
        source_file = os.path.join(folder, filename)
        destination_file = os.path.join(destination_folder, filename)
        
        # Check if it's a file
        if os.path.isfile(source_file):
            # Copy file to the destination folder
            shutil.copy(source_file, destination_file)
            print(f"Copied: {filename}")

print("All files have been successfully copied to the combined dataset folder.")
