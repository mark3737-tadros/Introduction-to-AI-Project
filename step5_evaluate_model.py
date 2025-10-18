"""
step5_evaluate_model.py

This module evaluates the trained model by printing 
a classification report and confusion matrix.
"""

from sklearn.metrics import classification_report, confusion_matrix
import joblib

def evaluate_model():
    """
    Loads the trained model and test data,
    makes predictions, and prints evaluation metrics.
    """

    # Load the trained model and test data
    model, X_test, y_test = joblib.load("data/trained_model.pkl")

    # Predict the labels for the test set
    y_pred = model.predict(X_test)
    print("Step 5: Evaluation")

    # Display first 10 predictions vs actual labels
    print("First 10 predictions:", y_pred[:10])
    print("Actual labels:      ", y_test[:10])

    # Print the classification report (precision, recall, f1-score)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Print the confusion matrix
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

