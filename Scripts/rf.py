import numpy as np
import cv2
import pandas as pd
from skimage.feature import hog
from skimage import exposure
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def extract_gabor_features(image, num_orientations=8):
    kernels = []
    for theta in np.linspace(0, np.pi, num_orientations, endpoint=False):
        for sigma in (1, 3):
            for frequency in (0.1, 0.3):
                gabor = cv2.getGaborKernel((21, 21), sigma, theta, frequency, 0.5, 0, ktype=cv2.CV_32F)
                kernels.append(gabor)

    gabor_features = []
    for kernel in kernels:
        filtered_image = cv2.filter2D(image, cv2.CV_8UC3, kernel)
        gabor_features.append(filtered_image)

    return np.array(gabor_features)

def extract_hog_features(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features, hog_image = hog(gray_image, pixels_per_cell=(16, 16),
                               cells_per_block=(2, 2), visualize=True)
    hog_image_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))
    return features, hog_image_rescaled

def extract_fourier_features(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    f_transform = np.fft.fft2(gray_image)
    f_transform_shifted = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.log(np.abs(f_transform_shifted) + 1)
    return magnitude_spectrum

def process_images(image_paths):
    features_list = []
    
    for path in image_paths:
        img = cv2.imread(path)
        if img is not None:
            gabor_features = extract_gabor_features(img)
            hog_features, _ = extract_hog_features(img)
            fourier_features = extract_fourier_features(img)
            
            # Flatten the feature arrays and concatenate
            combined_features = np.concatenate([gabor_features.flatten(), hog_features, fourier_features.flatten()])
            features_list.append(combined_features)
            print(f"Processed image: {path}")  # Print processed image path

    return np.array(features_list)

# Load dataset from Excel
train_data = pd.read_excel(r"D:\new\final_train_combined.xlsx")
test_data = pd.read_excel(r"D:\new\final_test_combined.xlsx")

# Extract image paths and labels
X_train_paths = train_data['image_path'].values  # Adjust the column name as necessary
y_train = train_data['class'].values  # Adjust the column name as necessary
X_test_paths = test_data['image_path'].values  # Adjust the column name as necessary
y_test = test_data['class'].values  # Adjust the column name as necessary

# Process images to extract features
print("Extracting features from training images...")
extracted_train_features = process_images(X_train_paths)
print("Feature extraction from training images completed.")

print("Extracting features from testing images...")
extracted_test_features = process_images(X_test_paths)
print("Feature extraction from testing images completed.")

# Train a Random Forest Classifier
print("Training the Random Forest Classifier...")
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(extracted_train_features, y_train)
print("Training completed.")

# Make predictions on the test set
print("Making predictions on the test set...")
y_pred = classifier.predict(extracted_test_features)

# Evaluate the model
print("Evaluating the model...")
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Evaluation completed.")
