import cv2
import numpy as np
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("saved_model/traffic_sign_model.h5")

# Load image
image_path = "dataset/test/00002.png"

image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    exit()

image = cv2.resize(image, (32, 32))
image = image / 255.0
image = np.expand_dims(image, axis=0)

# Predict
prediction = model.predict(image)
class_id = np.argmax(prediction)

print("Predicted Traffic Sign Class:", class_id)