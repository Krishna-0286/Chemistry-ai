# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Import the fingerprint function we just created
from src.chemistry import smiles_to_fingerprint

def train_and_save():
    print("1. Loading Tox21 dataset...")
    url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
    df = pd.read_csv(url)[['smiles', 'SR-p53']].dropna()
    
    # We will use a random sample of 2000 rows to make training FAST for Version 1
    df = df.sample(2000, random_state=42)
    
    print(f"2. Converting {len(df)} SMILES to Morgan Fingerprints...")
    # Apply fingerprint function to every SMILES string
    df['fp'] = df['smiles'].apply(smiles_to_fingerprint)
    
    # Drop any rows where RDKit failed to generate a fingerprint
    df = df.dropna(subset=['fp'])
    
    print("3. Preparing X (features) and y (target)...")
    X = np.vstack(df['fp'].values) # Stack arrays into a 2D matrix
    y = df['SR-p53'].values
    
    print("4. Splitting into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("5. Training Logistic Regression...")
    # class_weight='balanced' helps because toxic molecules are rare in the dataset
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # Evaluate
    accuracy = model.score(X_test, y_test)
    print(f"✅ Training Complete! Test Accuracy: {accuracy * 100:.2f}%")
    
    print("6. Saving model...")
    joblib.dump(model, "models/model.pkl")
    print("🎉 Model saved to models/model.pkl")

if __name__ == "__main__":
    train_and_save()