import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from PIL import Image
import os
from tqdm import tqdm  # Import tqdm for progress bar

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

# Image transformations for training and testing
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize for EfficientNet
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # Normalization
])

# Load datasets using the updated paths
train_label_file = r"D:\new\hope\final_train.xlsx"
train_image_dir = r"D:\new\hope\aug_train"
test_label_file = r"D:\new\hope\final.xlsx"
test_image_dir = r"D:\new\hope\combined_test"

train_df = pd.read_excel(train_label_file)
print("Training labels loaded successfully.")

test_df = pd.read_excel(test_label_file)
print("Testing labels loaded successfully.")

train_dataset = CustomImageDataset(train_df, train_image_dir, transform=transform)
print("Training dataset created successfully.")

test_dataset = CustomImageDataset(test_df, test_image_dir, transform=transform)
print("Testing dataset created successfully.")

# DataLoader for batching
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
print("Training DataLoader created successfully.")

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
print("Testing DataLoader created successfully.")

# Define the model using EfficientNetB0 as the base model with updated weights
weights = models.EfficientNet_B0_Weights.DEFAULT
model = models.efficientnet_b0(weights=weights)
print("Model initialized with EfficientNetB0.")

# Modify the classifier for binary classification
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(model.classifier[1].in_features, 1),
    nn.Sigmoid()  # Sigmoid for binary classification
)
print("Classifier modified for binary classification.")

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print("Model moved to device:", device)

# Loss function and optimizer
criterion = nn.BCELoss()  # Binary cross-entropy
optimizer = optim.Adam(model.parameters(), lr=0.001)
print("Loss function and optimizer defined.")

# Training loop
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    
    # Use tqdm to create a progress bar for the training loop
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch"):
        images, labels = images.to(device), labels.to(device).float().unsqueeze(1)  # For BCELoss, labels must be float

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Calculate accuracy
        preds = (outputs > 0.5).cpu().numpy().astype(int)
        correct_predictions += (preds.flatten() == labels.cpu().numpy()).sum()
        total_predictions += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = correct_predictions / total_predictions

    print(f"Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy * 100:.2f}%")

# Save the trained model in .pth format
model_save_path = r"D:\new\hope\efficientnet_model.pth"
torch.save(model.state_dict(), model_save_path)
print(f"Model saved to: {model_save_path}")

# Evaluation
model.eval()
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
