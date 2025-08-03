import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Paths to dataset and saved model
model_path = r"D:\new\new_aug_trained_efficientnet_model.h5" # Path to your saved model
test_label_file = r"D:\new\final_test_combined_labels.xlsx" # Test dataset labels file
test_image_dir = r"D:\new\augmented_test"  # Directory for test images

# Load the saved model
model = load_model(model_path)

# Load test labels and ensure 'class' column is of string type for binary classification
test_label_df = pd.read_excel(test_label_file)
test_label_df['class'] = test_label_df['class'].astype(str)

# ImageDataGenerator for testing (only rescaling)
test_datagen = ImageDataGenerator(rescale=1./255)

# Create testing generator (no shuffling during evaluation)
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_label_df,
    directory=test_image_dir,
    x_col='image_path',
    y_col='class',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False  # No shuffling to keep the original order
)

# Evaluate the model on the test dataset
test_loss, test_accuracy = model.evaluate(test_generator)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Get predictions (probabilities)
predictions = model.predict(test_generator)
# Convert probabilities to binary predictions (0 or 1)
predicted_classes = (predictions > 0.5).astype(int)

# Get true labels from the test generator
true_classes = test_generator.classes

# Calculate metrics
accuracy = accuracy_score(true_classes, predicted_classes)
precision = precision_score(true_classes, predicted_classes)
recall = recall_score(true_classes, predicted_classes)
f1 = f1_score(true_classes, predicted_classes)

# Print calculated metrics
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1 Score: {f1 * 100:.2f}%")

# Confusion matrix
conf_matrix = confusion_matrix(true_classes, predicted_classes)

# Plot confusion matrix using seaborn
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Class 0', 'Class 1'], yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Class-wise accuracy
true_positive_class_0 = conf_matrix[0][0]
true_positive_class_1 = conf_matrix[1][1]
total_class_0 = conf_matrix[0][0] + conf_matrix[0][1]
total_class_1 = conf_matrix[1][0] + conf_matrix[1][1]

class_0_accuracy = true_positive_class_0 / total_class_0
class_1_accuracy = true_positive_class_1 / total_class_1

print(f"Class 0 Accuracy: {class_0_accuracy * 100:.2f}%")
print(f"Class 1 Accuracy: {class_1_accuracy * 100:.2f}%")
