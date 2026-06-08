import argparse
from pathlib import Path
import pickle
import pandas as pd
from sklearn.mixture import GaussianMixture
from .data_preprocessing import load_data, preprocess, fit_scaler
from .utils import save_pickle


def train(data_path: str, n_components: int = 3, model_path: str = 'ML_Project/models/model.pkl', scaler_path: str = 'ML_Project/models/scaler.pkl'):
    df = load_data(data_path)
    X = preprocess(df)
    scaler, Xs = fit_scaler(X)
    gmm = GaussianMixture(n_components=n_components, random_state=42)
    gmm.fit(Xs)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    save_pickle(gmm, model_path)
    save_pickle(scaler, scaler_path)
    print(f"Trained GMM with {n_components} components and saved to {model_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--k', type=int, default=3)
    args = parser.parse_args()
    train(args.data, n_components=args.k)
