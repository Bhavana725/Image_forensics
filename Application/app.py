from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

# Initialize the Flask application
app = Flask(__name__)

# Load the trained model
model = models.efficientnet_b0(weights='DEFAULT')
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(model.classifier[1].in_features, 1),
    nn.Sigmoid()
)
model.load_state_dict(torch.load("D:/new/hope/efficientnet_model.pth"))
model.eval()

# Define the image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@app.route('/')
def home():
    return render_template('gui.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify(error="No image provided"), 400
    
    file = request.files['image']
    
    if not file:
        return jsonify(error="No image file found"), 400

    # Process the image
    img_bytes = file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    image = transform(image).unsqueeze(0)  # Add batch dimension

    # Move the image to the same device as the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = image.to(device)
    model.to(device)

    # Make prediction
    with torch.no_grad():
        output = model(image)
        is_adversarial = output.item() > 0.5  # Assuming 0.5 threshold for adversarial
        confidence = output.item() * 100

    return jsonify(is_adversarial=is_adversarial, confidence=confidence)

if __name__ == '__main__':
    app.run(debug=True)
