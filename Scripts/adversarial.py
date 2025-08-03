import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Load the trained CNN model
model = tf.keras.models.load_model(r"D:\new\autoencoder_model.h5")

# Path for the input image
image_path = r"C:\Users\Bhavana\Downloads\2fm.png"

# Path to save the adversarial image
adversarial_save_path = r"D:\new\2fm_adv.png"

# FGSM function to generate adversarial examples
def generate_adversarial_image(model, image, epsilon=0.01):
    image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
    image_tensor = tf.expand_dims(image_tensor, axis=0)  # Add batch dimension
    
    with tf.GradientTape() as tape:
        tape.watch(image_tensor)
        prediction = model(image_tensor)
        
        # Assuming binary classification, targeting the opposite class
        target = tf.zeros_like(prediction)  # Targeting class 0 for the adversarial attack
        
        # Adjust this target based on the number of classes in your model if needed
        loss = tf.keras.losses.binary_crossentropy(target, prediction, from_logits=False)
    
    gradient = tape.gradient(loss, image_tensor)
    signed_grad = tf.sign(gradient)
    adversarial_image = image_tensor + epsilon * signed_grad
    adversarial_image = tf.clip_by_value(adversarial_image, 0.0, 1.0)  # Keep pixel values in [0, 1]
    
    return adversarial_image.numpy()[0]  # Remove batch dimension

# Load and preprocess the image
image = np.array(Image.open(image_path).resize((128, 128))) / 255.0  # Resize to model input size

# Generate the adversarial image
adversarial_image = generate_adversarial_image(model, image)

# Save the adversarial image
Image.fromarray((adversarial_image * 255).astype(np.uint8)).save(adversarial_save_path)

print(f"Adversarial image saved at {adversarial_save_path}")
