import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os


def train_and_save_model():
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)

    # Load the dataset (you'll need to download this from Kaggle)
    # Place heart.csv in the project root directory
    try:
        df = pd.read_csv('heart.csv')
        print("Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
    except FileNotFoundError:
        print("Error: heart.csv not found. Please download from Kaggle and place in project root.")
        return

    # Prepare features and target
    X = df.drop('target', axis=1)
    y = df['target']

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train a Random Forest classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions and calculate accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy:.4f}")

    # Save the model
    model_path = 'model/heart_model.joblib'
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

    # Save feature names
    feature_names = list(X.columns)
    joblib.dump(feature_names, 'model/feature_names.joblib')
    print("Feature names saved")

    return model, feature_names, accuracy


if __name__ == "__main__":
    train_and_save_model()