import pandas as pd
import shutil
import os

# Define paths
excel_file = r"D:\new\final_test_combined_labels.xlsx"  # Excel file path
destination_folder = r"D:\new\aug_on_adv_original"  # Destination folder

# Create the destination folder if it doesn't exist
if not os.path.exists(destination_folder):
    os.makedirs(destination_folder)

# Load the Excel sheet
df = pd.read_excel(excel_file)

# Track missing files
missing_files = []

# Track how many images were successfully copied
copied_count = 0

# Loop over each row in the DataFrame
for index, row in df.iterrows():
    image_path = row['image_path']  # The column with image paths
    
    # Check if the image file exists at the given path
    if os.path.exists(image_path):
        # Get the file name
        image_filename = os.path.basename(image_path)
        
        # Define the destination path
        destination_path = os.path.join(destination_folder, image_filename)
        
        # Copy the image to the destination folder
        shutil.copy(image_path, destination_path)
        copied_count += 1
    else:
        # Log missing files
        missing_files.append(image_path)

# Print summary
print(f"Total instances in Excel sheet: {len(df)}")
print(f"Total images copied: {copied_count}")
print(f"Missing or incorrect image paths: {len(missing_files)}")

# Save the missing files to a text file for review
if missing_files:
    missing_file_log = os.path.join(destination_folder, "missing_files_log.txt")
    with open(missing_file_log, 'w') as f:
        for file in missing_files:
            f.write(file + "\n")
    print(f"Missing file paths saved to: {missing_file_log}")
else:
    print("All files were copied successfully.")
