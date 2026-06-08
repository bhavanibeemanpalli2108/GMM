import pandas as pd
import numpy as np
from .data_preprocessing import preprocess
from .utils import load_pickle


def predict(data: pd.DataFrame, model_path: str, scaler_path: str):
    X = preprocess(data)
    scaler = load_pickle(scaler_path)
    Xs = scaler.transform(X)
    gmm = load_pickle(model_path)
    labels = gmm.predict(Xs)
    return labels


def predict_from_csv(csv_path: str, model_path: str, scaler_path: str):
    df = pd.read_csv(csv_path)
    labels = predict(df, model_path, scaler_path)
    df['gmm_cluster'] = labels
    return df
