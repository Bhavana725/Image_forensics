import pandas as pd
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Paths to image directories and label files
train_image_dir = r"D:\new\combined_train"
train_label_file = r"D:\new\combined_train.xlsx"
test_image_dir = r"D:\new\combined_test"
test_label_file = r"D:\new\combined_test.xlsx"

# Load the training labels
train_label_df = pd.read_excel(train_label_file)
# Ensure the class column values are converted to strings
train_label_df['class'] = train_label_df['class'].astype(str)

# Load the testing labels
test_label_df = pd.read_excel(test_label_file)
# Ensure the class column values are converted to strings
test_label_df['class'] = test_label_df['class'].astype(str)

# Split training data into train and validation sets (80% train, 20% validation)
from sklearn.model_selection import train_test_split
train_df, val_df = train_test_split(train_label_df, test_size=0.2, stratify=train_label_df['class'])

# Create ImageDataGenerators for data augmentation and preprocessing
train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

# Use a separate generator for validation/test (no augmentation, just rescaling)
val_test_datagen = ImageDataGenerator(rescale=1./255)

# Setup the train data generator
train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    directory=train_image_dir,
    x_col='image_path',  
    y_col='class',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

# Setup the validation data generator
val_generator = val_test_datagen.flow_from_dataframe(
    dataframe=val_df,
    directory=train_image_dir,
    x_col='image_path',  
    y_col='class',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

# Setup the test data generator (no augmentation, only rescaling)
test_generator = val_test_datagen.flow_from_dataframe(
    dataframe=test_label_df,
    directory=test_image_dir,
    x_col='image_path',  
    y_col='class',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False  # Important to set shuffle=False for test data
)

# Define the model architecture using EfficientNetB0
model = Sequential([
    EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3)),
    GlobalAveragePooling2D(),
    Dense(512, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification
])

# Compile the model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model with validation data
history = model.fit(
    train_generator,
    epochs=10,  # Adjust epochs as needed
    validation_data=val_generator,
    verbose=1
)

# Evaluate the model on the test data
test_loss, test_accuracy = model.evaluate(test_generator)
print(f"Test Accuracy: {test_accuracy*100:.2f}%")

# Generate predictions on test data
y_pred = model.predict(test_generator)
y_pred = (y_pred > 0.5).astype(int)  # Convert predictions to binary (0/1)

# Get the true labels from the test generator
y_true = test_generator.classes

# Generate confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:")
print(cm)

# Plot the confusion matrix
plt.figure(figsize=(6,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Class 0', 'Class 1'], yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Generate classification report
report = classification_report(y_true, y_pred, target_names=['Class 0', 'Class 1'])
print("Classification Report:")
print(report)
