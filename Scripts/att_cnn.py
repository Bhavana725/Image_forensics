import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Layer, Input, Conv2D, MaxPooling2D, Flatten, Dense, GlobalAveragePooling2D, Reshape
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import Sequence

# Define Attention Layer
class AttentionLayer(Layer):
    def __init__(self):
        super(AttentionLayer, self).__init__()

    def call(self, inputs):
        # Compute attention weights
        attention_weights = tf.nn.softmax(inputs, axis=1)
        context_vector = tf.reduce_sum(attention_weights * inputs, axis=1)
        return context_vector

# Create CNN with Attention
def create_cnn_with_attention(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv2D(32, (3, 3), activation='relu')(inputs)
    x = MaxPooling2D((2, 2))(x)
    
    x = Conv2D(64, (3, 3), activation='relu')(x)
    x = MaxPooling2D((2, 2))(x)

    x = GlobalAveragePooling2D()(x)  # Use global pooling before attention
    x = Reshape((1, -1))(x)  # Reshape to ensure correct dimensionality for attention
    x = AttentionLayer()(x)

    x = Dense(128, activation='relu')(x)
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=inputs, outputs=outputs)
    return model

# Custom Data Generator
class CustomDataGenerator(Sequence):
    def __init__(self, excel_path, batch_size=32, image_size=(224, 224)):
        self.data = pd.read_excel(excel_path)
        self.batch_size = batch_size
        self.image_size = image_size
        self.indices = np.arange(len(self.data))

    def __len__(self):
        return int(np.ceil(len(self.data) / self.batch_size))

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_data = self.data.iloc[batch_indices]
        
        images = []
        labels = []
        
        for _, row in batch_data.iterrows():
            img_path = row['image_path']  # Assuming the column is named 'image_path'
            label = row['class']           # Assuming the column is named 'label'
            img = load_img(img_path, target_size=self.image_size)
            img = img_to_array(img) / 255.0
            images.append(img)
            labels.append(label)
        
        return np.array(images), np.array(labels)

# Set paths
train_excel_path = "D:\\new\\final_train_combined.xlsx"
test_excel_path = "D:\\new\\final_test_combined.xlsx"

# Create data generators
train_data = CustomDataGenerator(train_excel_path)
test_data = CustomDataGenerator(test_excel_path)

# Create model
model = create_cnn_with_attention(input_shape=(224, 224, 3))
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Callbacks for saving the best model and early stopping
checkpoint = ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True, mode='max')
early_stopping = EarlyStopping(monitor='val_accuracy', patience=5, mode='max', restore_best_weights=True)

# Train the model
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=3,
    callbacks=[checkpoint, early_stopping],
    verbose=1  # Set to 1 for live progress
)

# Save the final model
model.save('final_model.keras')

# Evaluate the model
loss, accuracy = model.evaluate(test_data)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Predict labels for the test set
test_data.indices = np.arange(len(test_data.data))  # Reset test data generator indices
predictions = model.predict(test_data)
predicted_classes = np.where(predictions > 0.5, 1, 0).flatten()

# True labels
true_classes = test_data.data['label'].values  # Assuming the column is named 'label'

# Print Classification Report
report = classification_report(true_classes, predicted_classes)
print(report)

# Plot Confusion Matrix
cm = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(true_classes), yticklabels=np.unique(true_classes))
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Optional: Save training history to Excel
history_df = pd.DataFrame(history.history)
history_df.to_excel("D:\\new\\training_history.xlsx", index=False)
