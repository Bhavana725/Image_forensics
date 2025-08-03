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

# Create an ImageDataGenerator for data augmentation and preprocessing
datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

# Setup the train data generator
train_generator = datagen.flow_from_dataframe(
    dataframe=train_label_df,
    directory=train_image_dir,
    x_col='image_path',  # Ensure this column matches the one in your training labels
    y_col='class',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

# Setup the test data generator (no augmentation for validation/test data)
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_label_df,
    directory=test_image_dir,
    x_col='image_path',  # Ensure this column matches the one in your test labels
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
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(
    train_generator,
    epochs=5,
    validation_data=None,  # You can use validation data from the training set if needed
    verbose=1
)

# Evaluate the model on the test data
test_loss, test_accuracy = model.evaluate(test_generator)
print(f"Test Accuracy: {test_accuracy*100:.2f}%")

# Generate predictions
y_pred = model.predict(test_generator)
y_pred = (y_pred > 0.5).astype(int)  # Convert predictions to binary

# Get the true labels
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

# Generate the classification report
report = classification_report(y_true, y_pred, target_names=['Class 0', 'Class 1'])
print("Classification Report:")
print(report)
