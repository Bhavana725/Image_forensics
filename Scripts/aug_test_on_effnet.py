import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import seaborn as sns
import matplotlib.pyplot as plt

# Paths to dataset and image directories
train_label_file = r"D:\new\final_train_combined_labels.xlsx"  # Augmented + original labels
train_image_dir = r"D:\new\augmented_train"  # Directory for the combined dataset
test_label_file = r"D:\new\final_test_combined_labels.xlsx" # Test dataset labels
test_image_dir = r"D:\new\augmented_test"   # Directory for the test dataset
model_save_path = r"D:\new\new_aug_trained_efficientnet_model.h5"  # Path to save the trained model

# Load the training labels
train_label_df = pd.read_excel(train_label_file)
train_label_df['class'] = train_label_df['class'].astype(str)

# ImageDataGenerator for training (data augmentation + rescaling)
train_datagen = ImageDataGenerator(rescale=1./255)

# Create training generator using the combined dataset
train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_label_df,
    directory=train_image_dir,
    x_col='image_path',
    y_col='class',
    target_size=(224, 224),  # Target size for EfficientNetB0
    batch_size=32,  # Number of images processed at a time
    class_mode='binary'  # Binary classification mode
)

# Load the test labels
test_label_df = pd.read_excel(test_label_file)
test_label_df['class'] = test_label_df['class'].astype(str)

# ImageDataGenerator for testing (only rescaling)
test_datagen = ImageDataGenerator(rescale=1./255)

# Create the test generator
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_label_df,
    directory=test_image_dir,
    x_col='image_path',
    y_col='class',
    target_size=(224, 224),  # Target size for EfficientNetB0
    batch_size=32,  # Number of images processed at a time
    class_mode='binary',  # Binary classification
    shuffle=False  # Do not shuffle during evaluation
)

# Define the model using EfficientNetB0 as the base model
model = Sequential([
    EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3)),  # Pretrained base
    GlobalAveragePooling2D(),  # Global average pooling layer
    Dense(512, activation='relu'),  # Fully connected layer with ReLU activation
    Dense(1, activation='sigmoid')  # Output layer for binary classification (sigmoid for probabilities)
])

# Compile the model with Adam optimizer and binary crossentropy loss
model.compile(
    optimizer=Adam(),
    loss='binary_crossentropy',
    metrics=['accuracy']  # Track accuracy during training and evaluation
)

# Train the model
history = model.fit(
    train_generator,
    epochs=5,  # Number of training epochs
    validation_data=test_generator,  # Validate on the test data
    verbose=1  # Show detailed output during training
)

# Evaluate the model on the test dataset
test_loss, test_accuracy = model.evaluate(test_generator)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")  # Print test accuracy as a percentage

# Save the model after training
model.save(model_save_path)
print(f"Model saved to: {model_save_path}")

# Make predictions on the test dataset
predictions = model.predict(test_generator)
predicted_classes = (predictions > 0.5).astype("int32").flatten()  # Sigmoid output thresholded at 0.5

# Get the true labels from the test generator
true_classes = test_generator.classes

# Calculate and print Accuracy, Precision, Recall, F1-Score
accuracy = accuracy_score(true_classes, predicted_classes)
precision = precision_score(true_classes, predicted_classes)
recall = recall_score(true_classes, predicted_classes)
f1 = f1_score(true_classes, predicted_classes)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-Score: {f1:.2f}")

# Print detailed classification report (includes Precision, Recall, F1-score per class)
print("\nClassification Report:")
print(classification_report(true_classes, predicted_classes, target_names=test_generator.class_indices.keys()))

# Confusion Matrix
cm = confusion_matrix(true_classes, predicted_classes)

# Plot the confusion matrix using seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=test_generator.class_indices.keys(), yticklabels=test_generator.class_indices.keys())
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Calculate class-wise accuracy
class_wise_accuracy = cm.diagonal() / cm.sum(axis=1)
print("\nClass-wise Accuracy:")
for idx, class_name in enumerate(test_generator.class_indices.keys()):
    print(f"{class_name}: {class_wise_accuracy[idx] * 100:.2f}%")
