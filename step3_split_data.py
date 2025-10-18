"""
step3_split_data.py

This module splits the dataset into training and testing sets
and saves the split using joblib for reuse.
"""

from sklearn.model_selection import train_test_split
import joblib

def split_data(digits):
    """
    Splits the dataset into training and testing sets (80/20 split)
    and saves the split data into a .pkl file.

    Args:
        digits (Bunch): The loaded digits dataset.
    """

    X = digits.data
    y = digits.target

    # Split the dataset: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Save the splits to a file for later use
    joblib.dump((X_train, X_test, y_train, y_test), "data/data_splits.pkl")
    print("Step 3: Data split into train and test.")

