"""
step4_train_model.py

This module trains a Logistic Regression model on the training set
and saves the trained model along with the test set.
"""

from sklearn.linear_model import LogisticRegression
import joblib

def train_model():
    """
    Loads the training data, trains a Logistic Regression classifier,
    and saves the model along with the test data.
    """

    # Load the training and testing data
    X_train, X_test, y_train, y_test = joblib.load("data/data_splits.pkl")

    # Initialize Logistic Regression model
    model = LogisticRegression(max_iter=10000)

    # Train (fit) the model
    model.fit(X_train, y_train)

    # Save the trained model along with the test data for evaluation
    joblib.dump((model, X_test, y_test), "data/trained_model.pkl")
    print("Step 4: Model trained and saved.")

