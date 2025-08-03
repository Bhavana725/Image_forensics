import os
import pandas as pd

# Directory for original images
original_dir = r"D:\new\hope\aug_train"  # Update this path to your original images directory
# Excel file path to save original image paths and labels
original_labels_excel_path = r"D:\new\hope\final_train.xlsx"  # Specify where you want to save the Excel file

# Prepare a list to hold image paths and labels
original_data = []

# Iterate through the original images directory
for file in os.listdir(original_dir):
    if file.endswith('.png') or file.endswith('.jpg') or file.endswith('.jpeg'):  # Adjust based on your image formats
        image_path = os.path.join(original_dir, file)  # Full path of the image
        
        # Assign class label based on whether 'adv' is in the filename
        if 'adv' in file.lower():
            label = 1  # 'adv' class
        else:
            label = 0  # original image class
        
        # Append the full image path and label to the list
        original_data.append({'image_path': image_path, 'class': label})

# Create a DataFrame from the list
original_df = pd.DataFrame(original_data)

# Save the DataFrame to an Excel file
original_df.to_excel(original_labels_excel_path, index=False)

print(f"Original image paths and labels saved to {original_labels_excel_path}.")
