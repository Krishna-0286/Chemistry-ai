# src/chemistry.py
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Draw
from rdkit.Chem import Descriptors
from rdkit import RDLogger

def validate_smiles(smiles):
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None

def smiles_to_fingerprint(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(list(fp))

def get_molecule_image(smiles):
    """Generates a PIL Image of the molecule from SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # Generate a 400x400 image
    return Draw.MolToImage(mol, size=(400, 400))

def get_molecule_properties(smiles):
    """Calculates basic molecular properties."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {
        "Molecular Weight": round(Descriptors.MolWt(mol), 2),
        "Number of Atoms": mol.GetNumAtoms(),
        "LogP (Lipophilicity)": round(Descriptors.MolLogP(mol), 2)
    }

# --- Test the visualization functions ---
if __name__ == "__main__":
    test_smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"  # Aspirin
    print(f"Testing Visualization for: {test_smiles}")
    
    # Test Image
    img = get_molecule_image(test_smiles)
    if img:
        print(f"✅ Image generated successfully! (Format: {img.format}, Size: {img.size})")
    
    # Test Properties
    props = get_molecule_properties(test_smiles)
    print("✅ Properties calculated:")
    for key, value in props.items():
        print(f"  - {key}: {value}")