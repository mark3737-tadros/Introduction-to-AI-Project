"""
step2_explore_data.py

This module explores the loaded dataset by printing its
dimensions and showing sample images with their labels.
"""

import matplotlib.pyplot as plt
import numpy as np

def explore_data(digits):
    """
    Explores the dataset by printing information about the data
    and displaying a few sample digit images.

    Args:
        digits (Bunch): The loaded digits dataset.
    """

    # Print the shape of images (8x8 pixels)
    print("Shape of images:", digits.images.shape)

    # Print the shape of flattened data (64 features per image)
    print("Shape of data (flattened):", digits.data.shape)

    # Print the shape of the target labels
    print("Target labels shape:", digits.target.shape)

    # Print all unique classes (0 to 9)
    print("Target classes:", np.unique(digits.target))

    # Display the first 5 images from the dataset
    for i in range(5):
        plt.gray()
        plt.matshow(digits.images[i])
        plt.title(f"Label: {digits.target[i]}")
        plt.show()

