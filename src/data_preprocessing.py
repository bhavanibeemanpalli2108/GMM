import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if col.lower().startswith("cust") or col.lower().endswith("id"):
            df.drop(columns=[col], inplace=True, errors='ignore')
    numeric = df.select_dtypes(include=[np.number]).fillna(df.median())
    return numeric


def fit_scaler(X, save_path=None):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump(scaler, f)
    return scaler, Xs


def load_csv_preview(path: str, n: int = 5) -> pd.DataFrame:
    return pd.read_csv(path).head(n)
