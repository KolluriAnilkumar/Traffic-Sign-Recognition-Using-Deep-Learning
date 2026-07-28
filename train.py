import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf

# Dataset path
train_path = "dataset/Train"

data = []
labels = []

print("Loading dataset...")

# Read all class folders
for class_id in range(43):
    folder = os.path.join(train_path, str(class_id))

    if not os.path.exists(folder):
        continue

    for image_name in os.listdir(folder):
        image_path = os.path.join(folder, image_name)

        try:
            image = cv2.imread(image_path)
            image = cv2.resize(image, (32, 32))
            data.append(image)
            labels.append(class_id)
        except:
            pass

print("Dataset Loaded Successfully!")
print("Total Images:", len(data))

# Convert to NumPy arrays
data = np.array(data)
labels = np.array(labels)
# Normalize images
data = data / 255.0

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Training Images :", X_train.shape)
print("Testing Images  :", X_test.shape)
print("Image Shape     :", data.shape)
print("Label Shape     :", labels.shape)
# Convert labels to one-hot encoding
y_train = tf.keras.utils.to_categorical(y_train, 43)
y_test = tf.keras.utils.to_categorical(y_test, 43)

# Build CNN model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(43, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nCNN Model Created Successfully!")

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Save model
model.save("saved_model/traffic_sign_model.h5")

print("\nModel saved successfully!")
