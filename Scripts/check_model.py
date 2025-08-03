import tensorflow as tf

# Load the saved model
model_path = r"D:\new\new_aug_trained_efficientnet_model.h5"
try:
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")

# Print model summary to verify
model.summary()
