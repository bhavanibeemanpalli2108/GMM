import io
import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import streamlit as st
import plotly.express as px


st.set_page_config(page_title="GMM Clustering — Credit Card", layout="wide")


def _inject_css():
    css = """
    <style>
    /* Aggressive override: force white background and black text for Streamlit elements */
    html, body, .stApp, [data-testid='stAppViewContainer'], .main, .block-container, .reportview-container, .css-1d391kg, .css-1y4p8pa {
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    /* Buttons, inputs, and headers */
    button, .stButton>button, .st-bt, input, select, textarea {
        color: #000000 !important;
        background-color: #ffffff !important;
        border-color: #000000 !important;
    }
    /* Dataframe/table text */
    .stDataFrame td, .stDataFrame th, .element-container, .css-18e3th9 {
        color: #000000 !important;
        background: #ffffff !important;
    }
    /* Plotly containers */
    .stPlotlyChart > div, .js-plotly-plot {
        background: #ffffff !important;
    }
    /* Ensure sidebar follows theme */
    .css-1d391kg, .css-1y4p8pa, .stSidebar {
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


@st.cache_data
def load_data(path: str):
    df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame):
    df = df.copy()
    # drop id-like columns
    for col in df.columns:
        if col.lower().startswith("cust") or col.lower().endswith("id"):
            df.drop(columns=[col], inplace=True, errors='ignore')
    numeric = df.select_dtypes(include=[np.number])
    # fill missing with median
    numeric = numeric.fillna(numeric.median())
    return numeric


def fit_gmm(X, n_components=3, covariance_type='full', random_state=42):
    gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type, random_state=random_state)
    labels = gmm.fit_predict(X)
    return gmm, labels


def pca_transform(X, n_components=2):
    pca = PCA(n_components=n_components, random_state=0)
    comps = pca.fit_transform(X)
    return pca, comps


def main():
    _inject_css()
    st.title("Gaussian Mixture Model — Credit Card Clustering")
    st.write("Unsupervised clustering using Gaussian Mixture Models (GMM).")

    left, right = st.columns([1, 3])

    with left:
        st.header("Controls")
        uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"]) 
        if uploaded is None:
            data_path = "Data/CC GENERAL.csv"
            st.caption("Using dataset: Data/CC GENERAL.csv — replace by uploading your own CSV if desired.")
            try:
                df = load_data(data_path)
            except Exception as e:
                st.error(f"Could not read default dataset at {data_path}: {e}")
                st.stop()
        else:
            df = pd.read_csv(uploaded)

        st.write(f"Dataset size: {df.shape[0]} rows × {df.shape[1]} cols")

        n_components = st.slider("GMM components (k)", min_value=1, max_value=10, value=3)
        cov_type = st.selectbox("Covariance type", options=['full', 'tied', 'diag', 'spherical'])
        random_state = st.number_input("Random seed", value=42, step=1)

        run = st.button("Run GMM")

    with right:
        st.header("Data preview")
        st.dataframe(df.head(100))

    if run:
        numeric = preprocess(df)
        if numeric.shape[1] < 2:
            st.error("Need at least two numeric features for PCA/visualization.")
            st.stop()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(numeric)

        gmm, labels = fit_gmm(X_scaled, n_components=n_components, covariance_type=cov_type, random_state=int(random_state))

        pca, comps = pca_transform(X_scaled, n_components=2)
        pc_df = pd.DataFrame(comps, columns=["PC1", "PC2"])
        result_df = df.copy().reset_index(drop=True)
        result_df['gmm_cluster'] = labels
        result_df['PC1'] = pc_df['PC1']
        result_df['PC2'] = pc_df['PC2']

        st.subheader("Cluster assignment summary")
        counts = result_df['gmm_cluster'].value_counts().sort_index()
        st.table(counts.rename_axis('cluster').reset_index(name='count'))

        if n_components > 1 and numeric.shape[0] >= n_components:
            try:
                sil = silhouette_score(X_scaled, labels)
                st.write(f"Silhouette score: {sil:.4f}")
            except Exception:
                st.write("Silhouette score: could not compute")

        fig = px.scatter(result_df, x='PC1', y='PC2', color=result_df['gmm_cluster'].astype(str), 
                         title='PCA projection colored by GMM cluster',
                         color_discrete_sequence=px.colors.qualitative.Dark24)
        fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', font_color='black')
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Cluster means (in original feature space)")
        try:
            centers = gmm.means_
            centers_unscaled = scaler.inverse_transform(centers)
            centers_df = pd.DataFrame(centers_unscaled, columns=numeric.columns)
            centers_df.index.name = 'cluster'
            st.dataframe(centers_df)
        except Exception:
            st.write("Could not compute cluster centers for this configuration.")

        st.download_button("Download labeled CSV", data=result_df.to_csv(index=False).encode('utf-8'), file_name='cc_gmm_labeled.csv')


if __name__ == '__main__':
    main()
