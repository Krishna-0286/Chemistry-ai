# src/predictor.py
import joblib
from src.generator import generate_smiles
from src.chemistry import validate_smiles, smiles_to_fingerprint

# Load the model once when the script starts
try:
    model = joblib.load("models/model.pkl")
except FileNotFoundError:
    print("Error: Model not found. Did you run train_model.py?")
    model = None

def generate_and_screen():
    """
    Generates molecules until a valid one is found, 
    then runs it through the ML model.
    """
    attempts = 0
    
    while True:
        attempts += 1
        
        # 1. Generate SMILES
        smiles = generate_smiles()
        
        # 2. Validate
        if not validate_smiles(smiles):
            continue  # Skip to the next loop iteration if invalid
            
        # 3. Convert to Morgan Fingerprint
        fp = smiles_to_fingerprint(smiles)
        
        if fp is None:
            continue
            
        # 4. ML Prediction
        fp_reshaped = fp.reshape(1, -1)
        prediction = model.predict(fp_reshaped)[0]
        probability = model.predict_proba(fp_reshaped)[0][1]
        
        # 5. Return the final data
        return {
            "smiles": smiles,
            "attempts": attempts,
            "prediction": "Toxic" if prediction == 1 else "Safe",
            "probability": float(probability)
        }

# --- Test the pipeline ---
if __name__ == "__main__":
    print("🧪 Running generation & screening pipeline 3 times...\n")
    for i in range(3):
        result = generate_and_screen()
        print(f"Run {i+1}:")
        print(f"  SMILES: {result['smiles']} (Found in {result['attempts']} attempts)")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Toxic Probability: {result['probability']:.2%}\n")