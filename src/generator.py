# src/generator.py
import random

def generate_smiles():
    """
    Simulates a generative AI model. 
    Returns one candidate SMILES string.
    """
    candidates = [
        "CCO",                          # Ethanol
        "CC(=O)OC1=CC=CC=C1C(=O)O",     # Aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", # Caffeine
        "C1=CC=CC=C1",                  # Benzene
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C", # Testosterone
        "C(C(=O)O)N",                   # Glycine
        "INVALID_SMILES_123",           # Intentional bad SMILES to test our error handling!
        "CC(C)(C)NCC(O)C1=CC(=C(C=C1)O)CO" # Albuterol
    ]
    
    # Randomly pick one candidate
    return random.choice(candidates)

# --- Test the function if run directly ---
if __name__ == "__main__":
    print("Testing simulated generation (5 samples):")
    for i in range(5):
        print(f"{i+1}: {generate_smiles()}")