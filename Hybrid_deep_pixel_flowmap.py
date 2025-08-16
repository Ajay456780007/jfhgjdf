import numpy as np
import cv2
import matplotlib.pyplot as plt
from keras.applications import ResNet101
from keras.models import Model
from tensorflow.keras.applications.resnet50 import preprocess_input

model = ResNet101(include_top=False, weights='imagenet')
model2 = Model(inputs=model.input, outputs=model.layers[1].output)


def hybrid_deep_pixel_flowmap(img):
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if len(img.shape) != 2:
        raise ValueError("Input image must be grayscale (2D array).")

    # Compute gradients (Sobel filter)
    grad_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)

    # Compute magnitude and angle
    magnitude, angle = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)

    # Normalize magnitude for visualization
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    # Create HSV image (H=angle, S=255, V=magnitude)
    hsv = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = np.uint8(angle / 2)  # Hue: direction
    hsv[..., 1] = 255  # Saturation
    hsv[..., 2] = np.uint8(magnitude)  # Value: gradient strength

    # Convert HSV to RGB for ResNet50 input (not BGR)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # Resize the image to 224x224 (required by ResNet50)
    rgb_resized = cv2.resize(rgb, (224, 224))

    # Preprocess the image for ResNet50
    rgb_resized = np.expand_dims(rgb_resized, axis=0)
    rgb_resized = preprocess_input(rgb_resized)

    # Predict using ResNet50
    out = model.predict(rgb_resized)

    # Process the output (assuming you want the second channel of the output)
    output = np.squeeze(out)
    final_out = output[:, :, 1]  # Just as an example
    final_out = cv2.resize(final_out, (224, 224))  # Resize to a desired size

    # Show result
    return final_out

