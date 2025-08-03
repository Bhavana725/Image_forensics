import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# Paths for training and testing datasets
train_image_dir = r"D:\new\combined_train"
train_label_file = r"D:\new\combined_train.xlsx"
test_image_dir = r"D:\new\combined_test"
test_label_file = r"D:\new\combined_test.xlsx"

# Load the training labels from the Excel file
train_labels_df = pd.read_excel(train_label_file)

# Check DataFrame structure for training labels
print("Training Labels DataFrame:\n", train_labels_df.head())

# Ensure labels are strings for binary classification
train_labels_df['class'] = train_labels_df['class'].astype(str)

# Data augmentation and preprocessing for training images
datagen = ImageDataGenerator(rescale=1.0/255)

# Training data generator
train_generator = datagen.flow_from_dataframe(
    dataframe=train_labels_df,
    directory=train_image_dir,
    x_col="image_path",  # Ensure this column matches your Excel file
    y_col="class",       # Ensure this column matches your Excel file
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',  # Assuming binary classification
    shuffle=True
)

# Log the number of training samples
print(f"Training samples: {train_generator.samples}")

# Build ResNet50 model for transfer learning
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
x = base_model.output
x = Flatten()(x)
x = Dense(1024, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)  # Binary classification (0 or 1)

# Create the model
model = Model(inputs=base_model.input, outputs=predictions)

# Freeze the base model layers
for layer in base_model.layers:
    layer.trainable = False

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Callbacks for early stopping and model checkpointing
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
model_checkpoint = ModelCheckpoint('best_model.keras', save_best_only=True, monitor='val_accuracy', mode='max')

# Train the model
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    epochs=5,  # Set to 5 for now, can increase as needed
    callbacks=[early_stopping, model_checkpoint]
)

# Save the trained model in .h5 format
model.save('resnet_forensics_final.h5')

### Testing and Evaluation

# Load the testing labels from the Excel file
test_labels_df = pd.read_excel(test_label_file)

# Check DataFrame structure for testing labels
print("Testing Labels DataFrame:\n", test_labels_df.head())

# Ensure labels are strings for binary classification
test_labels_df['class'] = test_labels_df['class'].astype(str)

# Test data generator
test_generator = datagen.flow_from_dataframe(
    dataframe=test_labels_df,
    directory=test_image_dir,
    x_col="image_path",
    y_col="class",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False  # Ensure labels are not shuffled
)

# Log the number of test samples
print(f"Test samples: {test_generator.samples}")

# Predict on the test data
test_generator.reset()
predictions = model.predict(test_generator, steps=len(test_generator), verbose=1)

# Convert predictions to binary classes (0 or 1)
predicted_classes = np.where(predictions > 0.5, 1, 0).flatten()

# Get true labels
true_classes = test_generator.classes

# Calculate metrics: accuracy, precision, recall, F1-score
accuracy = accuracy_score(true_classes, predicted_classes)
precision = precision_score(true_classes, predicted_classes)
recall = recall_score(true_classes, predicted_classes)
f1 = f1_score(true_classes, predicted_classes)

# Print the metrics
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

# Detailed classification report
print("\nClassification Report:\n")
print(classification_report(true_classes, predicted_classes, target_names=['Original', 'Adversarial']))

# Confusion matrix
cm = confusion_matrix(true_classes, predicted_classes)
print("\nConfusion Matrix:\n")
print(cm)

# Plot the confusion matrix
plt.figure(figsize=(6, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Original', 'Adversarial'], yticklabels=['Original', 'Adversarial'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Optional: Plot training history
plt.figure(figsize=(12, 4))

# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(loc='lower right')

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(loc='upper right')

plt.tight_layout()
plt.show()
