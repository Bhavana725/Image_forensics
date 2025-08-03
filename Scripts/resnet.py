import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import seaborn as sns
import matplotlib.pyplot as plt

# Set paths
original_train_dataset_dir = r"D:\new\train_dataset"
adversarial_train_dataset_dir = r"D:\new\adversarial_train"
original_test_dataset_dir = r"D:\new\test_dataset"
adversarial_test_dataset_dir = r"D:\new\adversarial_test"

# Load labels
original_train_labels_path = r"D:\new\train_labels.xlsx"
adversarial_train_labels_path = r"D:\new\adversarial_labels_train.xlsx"
original_test_labels_path = r"D:\new\test_labels.xlsx"
adversarial_test_labels_path = r"D:\new\adversarial_labels.xlsx"

# Read labels from Excel
original_train_df = pd.read_excel(original_train_labels_path)
adversarial_train_df = pd.read_excel(adversarial_train_labels_path)
original_test_df = pd.read_excel(original_test_labels_path)
adversarial_test_df = pd.read_excel(adversarial_test_labels_path)

# Print the number of entries in each DataFrame
print("Original Train Entries:", len(original_train_df))
print("Adversarial Train Entries:", len(adversarial_train_df))
print("Original Test Entries:", len(original_test_df))
print("Adversarial Test Entries:", len(adversarial_test_df))

# Combine the training and testing dataframes
combined_train_df = pd.concat([original_train_df, adversarial_train_df], ignore_index=True)
combined_test_df = pd.concat([original_test_df, adversarial_test_df], ignore_index=True)

# Convert the 'class' column to string type
combined_train_df['class'] = combined_train_df['class'].astype(str)
combined_test_df['class'] = combined_test_df['class'].astype(str)

# Print combined test entries to verify correctness
print("Combined Test Entries:", len(combined_test_df))

# Set parameters
img_height, img_width = 224, 224
batch_size = 32
num_classes = 2  # Binary classification

# Create ImageDataGenerators for train and test with augmentation
datagen_train = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

datagen_test = ImageDataGenerator(rescale=1./255)

# Training data generator
train_generator = datagen_train.flow_from_dataframe(
    dataframe=combined_train_df,
    directory=None,  # No base directory needed as paths are absolute
    x_col='image_path',  # Column containing image file paths
    y_col='class',       # Column with class labels (0 or 1)
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=True
)

# Testing data generator
test_generator = datagen_test.flow_from_dataframe(
    dataframe=combined_test_df,
    directory=None,  # No base directory needed as paths are absolute
    x_col='image_path',
    y_col='class',
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False  # No shuffling for testing
)

# Build the model using ResNet50 (pretrained)
def build_pretrained_model():
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))
    base_model.trainable = False  # Freeze the base model layers
    
    model = Sequential()
    model.add(base_model)
    model.add(GlobalAveragePooling2D())
    model.add(Dense(512, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))  # Binary output
    
    return model

# Initialize and compile the model
model = build_pretrained_model()
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Callbacks: Reduce LR on plateau and Early Stopping
lr_reduction = ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5, min_lr=1e-7)
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(train_generator,
                    epochs=5,  # Increase as needed
                    steps_per_epoch=train_generator.samples // batch_size,
                    validation_data=test_generator,
                    validation_steps=test_generator.samples // batch_size,
                    callbacks=[lr_reduction, early_stopping])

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

print(f"TP: {np.sum((y_true == 1) & (y_pred == 1))}")
print(f"FP: {np.sum((y_true == 0) & (y_pred == 1))}")
print(f"TN: {np.sum((y_true == 0) & (y_pred == 0))}")
print(f"FN: {np.sum((y_true == 1) & (y_pred == 0))}")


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
model.save(r"D:\new\pretrained_resnet50_model.h5")
