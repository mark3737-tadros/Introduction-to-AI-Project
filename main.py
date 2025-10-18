"""
main.py

This is the entry point of the project. It sequentially calls
the functions from each module to perform data loading, exploration,
splitting, model training, and evaluation.
"""

import os

# Create the data directory if it doesn't exist
os.makedirs("data", exist_ok=True)

from step1_load_data import load_data
from step2_explore_data import explore_data
from step3_split_data import split_data
from step4_train_model import train_model
from step5_evaluate_model import evaluate_model

def main():
    """
    Main function that runs the entire machine learning pipeline.
    """
    # Step 1: Load the data
    digits = load_data()

    # Step 2: Explore the data
    explore_data(digits)

    # Step 3: Split the data
    split_data(digits)

    # Step 4: Train the model
    train_model()

    # Step 5: Evaluate the model
    evaluate_model()

if __name__ == "__main__":
    main()

