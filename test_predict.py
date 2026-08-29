# test_predict.py
import joblib
from src.chemistry import smiles_to_fingerprint

def test_single_prediction():
    print("Loading model...")
    # Load the trained model from Step 4
    model = joblib.load("models/model.pkl")
    
    # Test molecule: Ethanol
    smiles = "CCO" 
    print(f"Testing SMILES: {smiles}")
    
    # 1. Convert SMILES to fingerprint
    fp = smiles_to_fingerprint(smiles)
    
    if fp is None:
        print("❌ Invalid SMILES.")
        return
        
    # 2. Reshape for scikit-learn (Model expects a 2D array, e.g., 1 row, 2048 columns)
    fp_reshaped = fp.reshape(1, -1)
    
    # 3. Make prediction
    prediction = model.predict(fp_reshaped)[0]
    
    # predict_proba returns probabilities for [Class 0, Class 1]. We want Class 1 (Toxic).
    probability = model.predict_proba(fp_reshaped)[0][1] 
    
    # 4. Display result
    result_text = "Toxic" if prediction == 1 else "Safe"
    
    print("\n--- Prediction Results ---")
    print(f"Prediction: {result_text}")
    print(f"Probability of being Toxic: {probability:.2%}")

if __name__ == "__main__":
    test_single_prediction()