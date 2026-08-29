# step2_data.py
import pandas as pd

def load_data():
    print("Downloading Tox21 dataset (this may take a few seconds)...")
    
    # DeepChem's public hosted Tox21 dataset
    url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
    
    # Load the compressed CSV directly from the web
    df = pd.read_csv(url)
    
    # Tox21 has multiple targets. We will use one ('SR-p53') for simplicity.
    target_col = "SR-p53"
    smiles_col = "smiles"
    
    # Keep only what we need and drop rows with missing values
    df = df[[smiles_col, target_col]].dropna()
    
    print("\n✅ Dataset Loaded Successfully!")
    print("-" * 40)
    print(f"Dataset columns: {list(df.columns)}")
    print(f"SMILES column: '{smiles_col}'")
    print(f"Target column: '{target_col}' (1 = Toxic, 0 = Safe)")
    print(f"Number of rows: {len(df)}")
    print("-" * 40)
    
    return df

if __name__ == "__main__":
    load_data()