import streamlit as st
from pathlib import Path
import pandas as pd
import sys

import streamlit as st


def _inject_css():
        css = """
        <style>
        html, body, .stApp, [data-testid='stAppViewContainer'], .main, .block-container {
            background-color: #ffffff !important;
            color: #000000 !important;
        }
        button, .stButton>button, input, select, textarea { color: #000000 !important; background-color: #ffffff !important; }
        .stDataFrame td, .stDataFrame th { color: #000000 !important; background: #ffffff !important; }
        </style>
        """
        st.markdown(css, unsafe_allow_html=True)

# Adapted from original app; data path is relative to ML_Project/app/
DATA_PATH = Path(__file__).resolve().parents[1] / 'data' / 'CC GENERAL.csv'

def main():
    st.set_page_config(page_title="GMM Clustering — Credit Card", layout="wide")
    _inject_css()
    st.title("Gaussian Mixture Model — Credit Card Clustering")
    st.write("Open `ML_Project/src/train.py` to train and `ML_Project/src/predict.py` to predict.")

    uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"]) 
    if uploaded is None:
        if not DATA_PATH.exists():
            st.error(f"Default dataset not found at {DATA_PATH}. Run the organizer script or upload a CSV.")
            st.stop()
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(uploaded)

    st.write(f"Dataset size: {df.shape[0]} rows × {df.shape[1]} cols")
    st.dataframe(df.head(100))

if __name__ == '__main__':
    main()
