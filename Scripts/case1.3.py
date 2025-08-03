import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, BatchNormalization, LeakyReLU, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# Parameters
image_size = (128, 128)  # Image size for resizing
batch_size = 32  # Batch size for training
epochs = 100  # Number of epochs for training
data_path = r"D:\new\preprocessed_dataset"  # Path to your dataset folder
noise_factor = 0.1  # Noise factor for input images

# Load and preprocess images
def load_images_from_folder(folder, image_size):
    images = []
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, image_size)  # Resize to 128x128
            img = img / 255.0  # Normalize to [0,1]
            images.append(img)
    return np.array(images)

# Load images
images = load_images_from_folder(data_path, image_size)
print(f"Loaded {len(images)} images from {data_path}")

# Split the data into train and validation sets
train_size = int(0.8 * len(images))
train_images = images[:train_size]
val_images = images[train_size:]

# Add random noise to images (denoising autoencoder approach)
train_noisy_images = train_images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=train_images.shape)
val_noisy_images = val_images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=val_images.shape)
train_noisy_images = np.clip(train_noisy_images, 0.0, 1.0)
val_noisy_images = np.clip(val_noisy_images, 0.0, 1.0)

# Build Denoising Autoencoder
def build_denoising_autoencoder(input_shape):
    input_img = Input(shape=input_shape)

    # Encoder
    x = Conv2D(64, (3, 3), padding='same')(input_img)  # Increased filters
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = MaxPooling2D((2, 2), padding='same')(x)
    
    x = Conv2D(128, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = MaxPooling2D((2, 2), padding='same')(x)
    
    x = Conv2D(256, (3, 3), padding='same')(x)  # More filters
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    encoded = MaxPooling2D((2, 2), padding='same')(x)

    # Decoder
    x = Conv2D(256, (3, 3), padding='same')(encoded)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = UpSampling2D((2, 2))(x)

    x = Conv2D(128, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = UpSampling2D((2, 2))(x)

    x = Conv2D(64, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = UpSampling2D((2, 2))(x)

    decoded = Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)  # Output layer for reconstruction

    autoencoder = Model(input_img, decoded)
    autoencoder.compile(optimizer='adam', loss='mean_squared_error', metrics=['accuracy'])  # Using MSE loss for pixel-level comparison
    return autoencoder

# Build and summarize the model
autoencoder = build_denoising_autoencoder(input_shape=(128, 128, 3))
autoencoder.summary()

# Data augmentation for more robust training
datagen = ImageDataGenerator(horizontal_flip=True, vertical_flip=True, zoom_range=0.2, rotation_range=20)

# Training the autoencoder
history = autoencoder.fit(
    datagen.flow(train_noisy_images, train_images, batch_size=batch_size),  # Use noisy inputs, but clean targets
    epochs=epochs,
    validation_data=(val_noisy_images, val_images)  # Noisy validation inputs, clean targets
)

# Visualizing reconstruction on validation images
decoded_imgs = autoencoder.predict(val_noisy_images)

# Displaying original, noisy, and reconstructed images
n = 10
plt.figure(figsize=(20, 6))
for i in range(n):
    # Original
    ax = plt.subplot(3, n, i + 1)
    plt.imshow(val_images[i])
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Noisy input
    ax = plt.subplot(3, n, i + 1 + n)
    plt.imshow(val_noisy_images[i])
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Reconstructed
    ax = plt.subplot(3, n, i + 1 + 2 * n)
    plt.imshow(decoded_imgs[i])
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()

# Print training accuracy and validation accuracy
train_loss, train_acc = autoencoder.evaluate(train_noisy_images, train_images)
val_loss, val_acc = autoencoder.evaluate(val_noisy_images, val_images)

print(f"Training Accuracy: {train_acc * 100:.2f}%")
print(f"Validation Accuracy: {val_acc * 100:.2f}%")

# Save the model
autoencoder.save("denoising_autoencoder_model.h5")
