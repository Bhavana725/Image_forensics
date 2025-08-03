import pandas as pd

# Paths to the Excel files
excel_files = [
    r"D:\new\train_labels.xlsx",
    r"D:\new\adversarial_labels_train.xlsx"
]

# Destination path for the combined Excel file
combined_excel_path = r"D:\new\final_train_combined.xlsx"

# Read and combine all Excel files
dfs = [pd.read_excel(file) for file in excel_files]  # Read each Excel file into a DataFrame
combined_df = pd.concat(dfs, ignore_index=True)  # Concatenate all DataFrames

# Save the combined DataFrame to a new Excel file
combined_df.to_excel(combined_excel_path, index=False)

print(f"All Excel files have been successfully combined and saved to {combined_excel_path}.")
