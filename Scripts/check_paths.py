import pandas as pd
import os

# List of Excel file paths (replace with your actual file paths)
excel_files = [
  r"D:\new\hope\final.xlsx",
r"D:\new\hope\final_train.xlsx"
]

# Loop over each Excel file
for file in excel_files:
    print(f"Checking image paths in {file}...")

    # Load the Excel sheet
    df = pd.read_excel(file)

    # Flag to track if any missing files are found
    missing_files_found = False

    # Loop over each row in the DataFrame
    for index, row in df.iterrows():
        image_path = row['image_path']  # Assuming the column name is 'image_path'
        
        # Check if the image file exists at the given path
        if not os.path.exists(image_path):
            missing_files_found = True
            break  # Exit the loop if any missing path is found

    # Print result for each Excel file
    if missing_files_found:
        print(f"{file} has incorrect image paths.")
    else:
        print(f"All image paths in {file} are correct.")
