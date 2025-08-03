import pandas as pd

# Define the paths for the Excel files
path1 = r"D:\new\test_labels.xlsx"
path2 = r"D:\new\adversarial_labels.xlsx"
destination_path = r"D:\new\combined_test.xlsx"

# Load the Excel files into DataFrames
train_labels_df = pd.read_excel(path1)
adversarial_labels_df = pd.read_excel(path2)

# Combine the two DataFrames
combined_df = pd.concat([train_labels_df, adversarial_labels_df], ignore_index=True)

# Save the combined DataFrame to a new Excel file
combined_df.to_excel(destination_path, index=False)

print("Excel sheets combined successfully!")
