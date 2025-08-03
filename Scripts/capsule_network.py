import numpy as np
import pandas as pd
import tensorflow as tf
from keras.layers import Input, Conv2D, Reshape, Lambda, Dense
from keras.models import Model
from keras.optimizers import Adam
from keras import backend as K
from keras.utils import to_categorical
from capsulelayers import CapsuleLayer, PrimaryCap, Length

# Load your dataset from Excel files
train_data = pd.read_excel(r"D:\new\final_train_combined.xlsx")
test_data = pd.read_excel(r"D:\new\final_test_combined.xlsx")

# Assuming the last column is the label and the rest are features
X_train = train_data.iloc[:, :-1].values  # All columns except the last
y_train = train_data.iloc[:, -1].values    # Last column
X_test = test_data.iloc[:, :-1].values      # All columns except the last
y_test = test_data.iloc[:, -1].values        # Last column

# Reshape the data if necessary (e.g., for images)
# Here we assume images are flattened. Adjust the shape according to your data.
# For example, if images are 28x28:
X_train = X_train.reshape((-1, 28, 28, 1))  # Change dimensions as needed
X_test = X_test.reshape((-1, 28, 28, 1))

# Normalize the data
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# One-hot encode labels
y_train = to_categorical(y_train, 10)  # Assuming 10 classes
y_test = to_categorical(y_test, 10)

# Capsule Network Architecture
def CapsNet(input_shape, n_class, num_routing):
    x = Input(shape=input_shape)
    conv1 = Conv2D(filters=256, kernel_size=9, strides=1, padding='valid', activation='relu')(x)
    primary_caps = PrimaryCap(conv1, dim_capsule=8, n_channels=32, kernel_size=9, strides=2, padding='valid')
    digit_caps = CapsuleLayer(num_capsule=n_class, dim_capsule=16, num_routing=num_routing)(primary_caps)
    out_caps = Length()(digit_caps)
    
    model = Model(x, out_caps)
    return model

# Margin loss
def margin_loss(y_true, y_pred):
    L = y_true * K.square(K.maximum(0., 0.9 - y_pred)) + 0.5 * (1 - y_true) * K.square(K.maximum(0., y_pred - 0.1))
    return K.mean(K.sum(L, 1))

# Create the Capsule Network model
input_shape = X_train.shape[1:]
n_class = 10
num_routing = 3

capsule_model = CapsNet(input_shape, n_class, num_routing)
capsule_model.compile(optimizer=Adam(), loss=margin_loss, metrics=['accuracy'])

# Train the Capsule Network
history = capsule_model.fit(X_train, y_train, batch_size=64, epochs=10, validation_data=(X_test, y_test))

# Save the Capsule model
capsule_model.save('capsule_model.h5')
