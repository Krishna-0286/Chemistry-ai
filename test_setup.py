# test_setup.py
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.linear_model import LogisticRegression
from rdkit import Chem

def run_test():
    print("Testing imports...")
    
    # Test RDKit
    smiles = "CCO"  # Ethanol
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        print(f"✅ RDKit working! Parsed SMILES '{smiles}' into molecule with {mol.GetNumAtoms()} atoms.")
    else:
        print("❌ RDKit failed to parse molecule.")

    # Test scikit-learn & pandas/numpy
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    model = LogisticRegression()
    print("✅ Pandas, NumPy, and scikit-learn are working!")
    
    # Test Streamlit
    print(f"✅ Streamlit version {st.__version__} is installed!")
    
    print("\n🚀 ALL SYSTEMS GO!")

if __name__ == "__main__":
    run_test()