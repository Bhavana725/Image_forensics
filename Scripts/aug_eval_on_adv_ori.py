import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
from PIL import Image
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Custom dataset to load images and labels
class CustomImageDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.df = dataframe
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.df.iloc[idx, 0])  # assuming 'image_path' column is 0th
        image = Image.open(img_path).convert("RGB")
        label = int(self.df.iloc[idx, 1])  # assuming 'class' column is 1st
        if self.transform:
            image = self.transform(image)
        return image, label

# Image transformations (must match the transformations used during training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize for EfficientNet
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # Normalization
])

# Load test dataset
test_label_file = r"D:\new\final_test_combined.xlsx"
test_image_dir = r"D:\new\final_test_combined"

test_df = pd.read_excel(test_label_file)
print("Testing labels loaded successfully.")

test_dataset = CustomImageDataset(test_df, test_image_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
print("Testing DataLoader created successfully.")

# Load the model (same architecture as used during training)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define the model and modify classifier for binary classification
model = models.efficientnet_b0(weights=None)  # Load without weights
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(model.classifier[1].in_features, 1),  # Binary classification
    nn.Sigmoid()
)
model = model.to(device)

# Load the saved model's weights
model_path = r"D:\new\hope\efficientnet_model.pth"
model.load_state_dict(torch.load(model_path))
print("Model loaded successfully from:", model_path)

# Set model to evaluation mode
model.eval()

# Evaluation
predictions = []
true_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        preds = (outputs > 0.5).cpu().numpy().astype(int).flatten()
        predictions.extend(preds)
        true_labels.extend(labels.numpy())

# Calculate Accuracy, Precision, Recall, F1-Score
accuracy = accuracy_score(true_labels, predictions)
precision = precision_score(true_labels, predictions)
recall = recall_score(true_labels, predictions)
f1 = f1_score(true_labels, predictions)

print(f"Final Evaluation - Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-Score: {f1:.2f}")

# Confusion Matrix
cm = confusion_matrix(true_labels, predictions)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()
