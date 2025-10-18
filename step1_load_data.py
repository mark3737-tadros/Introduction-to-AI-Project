"""
step1_load_data.py

This module is responsible for loading the digits dataset 
from sklearn.datasets. It contains one function to load 
the data and return it for further processing.
"""
from sklearn.datasets import load_digits

def load_data():
    """
    Loads the MNIST-like digits dataset.

    Returns:
        digits (Bunch): A dictionary-like object with data, images, and labels.
    """
    digits = load_digits()
    print("Step 1: Dataset loaded successfully.")
    return digits

