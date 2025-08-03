import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import seaborn as sns
import matplotlib.pyplot as plt

# Set paths
train_dataset_dir = r"D:\new\hope\aug_train"  # Train dataset directory
train_labels_path = r"D:\new\hope\final_train.xlsx"  # Train labels file
test_dataset_dir = r"D:\new\hope\combined_test"  # Test dataset directory
test_labels_path = r"D:\new\hope\final.xlsx"  # Test labels file

# Load labels for train and test datasets
train_labels_df = pd.read_excel(train_labels_path)
test_labels_df = pd.read_excel(test_labels_path)

# Convert 'class' column to string type to avoid errors
train_labels_df['class'] = train_labels_df['class'].astype(str)
test_labels_df['class'] = test_labels_df['class'].astype(str)

# Set parameters
img_height, img_width = 224, 224
batch_size = 32
num_classes = 2  # Binary classification

# Create ImageDataGenerators for train and test
datagen = ImageDataGenerator(rescale=1./255)

# Training data generator
train_generator = datagen.flow_from_dataframe(
    dataframe=train_labels_df,
    directory=train_dataset_dir,
    x_col='image_path',  # Column containing image file paths
    y_col='class',       # Column with class labels (0 or 1, now converted to strings)
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=True
)

# Testing data generator
test_generator = datagen.flow_from_dataframe(
    dataframe=test_labels_df,
    directory=test_dataset_dir,
    x_col='image_path',
    y_col='class',
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False  # No shuffling for testing
)

# Build the VGG16 model with transfer learning
def build_vgg16_model():
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))
    
    # Freeze the base model layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add custom layers on top of VGG16
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

# Initialize and compile the model
model = build_vgg16_model()
model.compile(optimizer=Adam(learning_rate=0.0001),  # Use a smaller learning rate for fine-tuning
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train the model
history = model.fit(train_generator,
                    epochs=10,  # Adjust the number of epochs as needed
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
model.save(r"D:\new\hope\vgg16_model.h5")
