import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# Paths
image_dir = r"D:\new\combined_dataset"
label_file = r"D:\new\combined_labels.xlsx"

# Load the labels from the Excel file
labels_df = pd.read_excel(label_file)

# Print column names to debug
print("Columns in the DataFrame:", labels_df.columns)

# Check the first few rows of the DataFrame
print(labels_df.head())

# Ensure labels are strings if binary classification
labels_df['class'] = labels_df['class'].astype(str)

# Define ImageDataGenerator for data augmentation and preprocessing
datagen = ImageDataGenerator(rescale=1.0/255, validation_split=0.2)  # 20% for validation

# Training and validation data generators
train_generator = datagen.flow_from_dataframe(
    dataframe=labels_df,
    directory=image_dir,
    x_col="image_path",  # Adjust to your actual column name for image paths
    y_col="class",       # Adjust to your actual column name for labels
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',  # Binary classification (original vs adversarial)
    subset='training'     # Use subset='training' for training data
)

validation_generator = datagen.flow_from_dataframe(
    dataframe=labels_df,
    directory=image_dir,
    x_col="image_path",
    y_col="class",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation'   # Use subset='validation' for validation data
)

# Print training and validation sample counts
print(f"Training samples: {train_generator.n}")
print(f"Validation samples: {validation_generator.n}")

# Build EfficientNetB0 model
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
x = base_model.output
x = Flatten()(x)  # Flatten the output of the last convolutional block
x = Dense(1024, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)  # Binary classification (0 or 1)

# Define the model
model = Model(inputs=base_model.input, outputs=predictions)

# Freeze the base model layers
for layer in base_model.layers:
    layer.trainable = False

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.n // train_generator.batch_size,  # Use integer division
    validation_data=validation_generator,
    validation_steps=validation_generator.n // validation_generator.batch_size,  # Use integer division
    epochs=5  # Adjust number of epochs based on your needs
)

# Save the trained model
model.save('efficientnet_forensics.h5')

### Testing and Evaluation

# Test data generator (using validation data here for simplicity)
test_generator = datagen.flow_from_dataframe(
    dataframe=labels_df,
    directory=image_dir,
    x_col="image_path",
    y_col="class",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation',  # Use validation set for testing in this case
    shuffle=False         # Shuffle should be false to ensure label ordering
)

# Predict on test data
test_generator.reset()
predictions = model.predict(test_generator, steps=len(test_generator), verbose=1)

# Convert predictions to binary classes
predicted_classes = np.where(predictions > 0.5, 1, 0).flatten()

# Get true labels
true_classes = test_generator.classes

# Calculate accuracy, precision, recall, and F1-score
accuracy = accuracy_score(true_classes, predicted_classes)
precision = precision_score(true_classes, predicted_classes)
recall = recall_score(true_classes, predicted_classes)
f1 = f1_score(true_classes, predicted_classes)

# Print the metrics
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

# Print detailed classification report
print("\nClassification Report:\n")
print(classification_report(true_classes, predicted_classes, target_names=['Original', 'Adversarial']))

# Confusion Matrix
cm = confusion_matrix(true_classes, predicted_classes)
print("\nConfusion Matrix:\n")
print(cm)

# Plot the Confusion Matrix
plt.figure(figsize=(6, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Original', 'Adversarial'], yticklabels=['Original', 'Adversarial'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()
