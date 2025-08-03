import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import seaborn as sns
import matplotlib.pyplot as plt

# Set paths for the datasets
train_dataset_dir = r"D:\new\train_dataset"
adversarial_train_dataset_dir = r"D:\new\adversarial_train"
test_dataset_dir = r"D:\new\test_dataset"
adversarial_test_dataset_dir = r"D:\new\adversarial_labels"

# Set paths for the labels
train_labels_path = r"D:\new\train_labels.xlsx"
adversarial_train_labels_path = r"D:\new\adversarial_labels_train.xlsx"
test_labels_path = r"D:\new\combined_test.xlsx"  # Changed to combined_test
train_labels_path_combined = r"D:\new\combined_train.xlsx"  # Changed to combined_train

# Load labels from Excel
train_labels_df = pd.read_excel(train_labels_path_combined)
adversarial_train_labels_df = pd.read_excel(adversarial_train_labels_path)
test_labels_df = pd.read_excel(test_labels_path)

# Convert class columns to string type
train_labels_df['class'] = train_labels_df['class'].astype(str)
adversarial_train_labels_df['class'] = adversarial_train_labels_df['class'].astype(str)
test_labels_df['class'] = test_labels_df['class'].astype(str)

# Combine the training labels
combined_train_df = pd.concat([train_labels_df, adversarial_train_labels_df], ignore_index=True)

# Check number of unique classes in test labels
unique_classes = test_labels_df['class'].unique()
print(f"Unique classes in test labels: {unique_classes}")

if len(unique_classes) < 2:
    raise ValueError("Test labels must contain both classes for binary classification.")

# Set parameters
img_height, img_width = 150, 150  # Resized dimensions
batch_size = 32
num_classes = 2  # Binary classification

# Create ImageDataGenerators for training and testing datasets
train_datagen = ImageDataGenerator(rescale=1./255)

# Combined training data generator (original + adversarial)
train_generator = train_datagen.flow_from_dataframe(
    dataframe=combined_train_df,  # Use the combined training DataFrame
    directory=train_dataset_dir,    # Base directory for training images
    x_col='image_path',             # Column containing image file paths
    y_col='class',                  # Column with class labels
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=True
)

# Testing data generator
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_labels_df,
    directory=test_dataset_dir,      # Base directory for test images
    x_col='image_path',
    y_col='class',
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False  # No shuffling for testing
)

# Build the deeper CNN model
def build_deeper_model():
    model = Sequential()
    
    model.add(Conv2D(64, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    model.add(Conv2D(256, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    model.add(Conv2D(512, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    model.add(Flatten())
    model.add(Dense(512, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))  # Binary output (0 or 1)
    
    return model

# Initialize and compile the model
model = build_deeper_model()
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train the model
history = model.fit(train_generator,
                    epochs=5,  # Adjust the number of epochs as needed
                    steps_per_epoch=train_generator.samples // batch_size,
                    validation_data=test_generator,
                    validation_steps=test_generator.samples // batch_size)

# Predict on test data
test_generator.reset()  # Reset the generator to avoid shuffling
y_pred_prob = model.predict(test_generator)
y_pred = (y_pred_prob > 0.5).astype(int).reshape(-1)  # Convert probabilities to class labels
y_true = test_generator.classes

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

# Print metrics
print(f"Accuracy: {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-Score: {f1:.2f}")

# Classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# Confusion matrix
conf_matrix = confusion_matrix(y_true, y_pred)

# Plot confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Class 0', 'Class 1'], yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# Save the model
model.save(r"D:\new\deeper_cnn_model.h5")
