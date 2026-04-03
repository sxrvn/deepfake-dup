import tensorflow as tf
import cv2
import numpy as np

print(" TensorFlow version:", tf.__version__)
print("OpenCV version:", cv2.__version__)
print("NumPy version:", np.__version__)

# Simple tensor test
a = tf.constant([[1, 2], [3, 4]])
b = tf.constant([[5, 6], [7, 8]])
print(" TensorFlow working, result:")
print(tf.matmul(a, b))