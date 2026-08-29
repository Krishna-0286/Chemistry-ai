# app.py
import streamlit as st
from src.predictor import generate_and_screen
from src.chemistry import get_molecule_image, get_molecule_properties

# Configure the page
st.set_page_config(page_title="AI Molecule Screening", page_icon="🧪", layout="centered")

# UI Header
st.title("🧪 AI Molecule Screening")
st.write("Generate a new molecule, validate it, and predict its toxicity using Machine Learning.")
st.markdown("---")

# Generate Button
if st.button("Generate Molecule", type="primary", use_container_width=True):
    with st.spinner("Generating and screening molecule..."):
        
        # 1. Run the pipeline (Generate -> Validate -> Fingerprint -> Predict)
        result = generate_and_screen()
        smiles = result['smiles']
        
        # 2. Get Visuals and Properties
        img = get_molecule_image(smiles)
        props = get_molecule_properties(smiles)
        
        # 3. Display Results beautifully
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Molecular Structure")
            if img:
                st.image(img, use_container_width=True)
            else:
                st.error("Image generation failed.")
                
        with col2:
            st.subheader("Screening Results")
            st.write(f"**SMILES:** `{smiles}`")
            
            # Color-coded predictions
            if result['prediction'] == "Safe":
                st.success(f"**Prediction:** {result['prediction']}")
            else:
                st.error(f"**Prediction:** {result['prediction']}")
                
            st.write(f"**Probability of Toxicity:** {result['probability']:.2%}")
            
            st.markdown("### Properties")
            for key, value in props.items():
                st.write(f"- **{key}:** {value}")
            
            st.caption(f"Valid molecule found in {result['attempts']} attempts.")