import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

def train_model():
    # Load dataset
    dataset_path = os.path.join('media', 'APA-DDoS-Dataset_balanced_dataset.csv')
    df = pd.read_csv(dataset_path)

    # Drop unwanted columns
    columns_to_drop = ['ip.src', 'ip.dst', 'frame.time']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')

    # Encode label
    le = LabelEncoder()
    df['Label'] = le.fit_transform(df['Label'])

    # Features & target
    X = df.drop('Label', axis=1)
    y = df['Label']

    # Fill missing values
    X = X.fillna(0)

    # Save column order (VERY IMPORTANT)
    joblib.dump(list(X.columns), "ml_models/columns.pkl")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save everything
    joblib.dump(model, "ml_models/ddos_model.pkl")
    joblib.dump(scaler, "ml_models/scaler.pkl")

    print("✅ Model, scaler, and columns saved!")

# Run training
if __name__ == "__main__":
    train_model()