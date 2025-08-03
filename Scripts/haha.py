import os
import pandas as pd

# Folder containing your images
image_folder = r"D:\new\augmented_test"

# List to store image paths and class labels
image_data = []

# Accepted image formats (can add more if needed)
accepted_formats = ('.jpg', '.jpeg', '.png', '.bmp')

# Traverse the folder and collect image paths
for root, dirs, files in os.walk(image_folder):
    for file in files:
        if file.lower().endswith(accepted_formats):
            image_path = os.path.join(root, file)
            # Append the image path and class label (0 in this case) to the list
            image_data.append({'image_path': image_path, 'class': 0})

# Convert the list into a pandas DataFrame
df = pd.DataFrame(image_data)

# Save the DataFrame to an Excel file
excel_file = r"D:\new\aug_test_labels.xlsx"
df.to_excel(excel_file, index=False)

print(f"Excel sheet with image paths and class labels saved at: {excel_file}")
