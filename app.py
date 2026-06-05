import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import linkage

import plotly.express as px
import plotly.figure_factory as ff

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Hierarchical Clustering Dashboard",
    layout="wide"
)

st.title("🌳 Hierarchical Clustering Dashboard")

# --------------------------------------------------
# CREATE FOLDERS
# --------------------------------------------------

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# --------------------------------------------------
# DEFAULT DATASET
# --------------------------------------------------

@st.cache_data
def load_default_data():

    file_path = "data/sample_customer_data.csv"

    if os.path.exists(file_path):
        return pd.read_csv(file_path)

    np.random.seed(42)

    customers = 300

    age = np.random.normal(40, 12, customers).astype(int)
    income = np.random.normal(70, 25, customers).astype(int)
    spending = np.random.normal(50, 20, customers).astype(int)

    age = np.clip(age, 18, 70)
    income = np.clip(income, 15, 150)
    spending = np.clip(spending, 1, 100)

    df = pd.DataFrame({
        "Age": age,
        "Annual Income": income,
        "Spending Score": spending
    })

    df.to_csv(file_path, index=False)

    return df

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("📂 Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    save_path = os.path.join(
        "data",
        uploaded_file.name
    )

    df.to_csv(save_path, index=False)

    st.sidebar.success("Uploaded dataset loaded.")

else:

    df = load_default_data()

    st.sidebar.info("Using built-in sample dataset.")

# --------------------------------------------------
# DOWNLOAD SAMPLE DATA
# --------------------------------------------------

sample_csv = load_default_data().to_csv(index=False)

st.sidebar.download_button(
    "Download Sample Dataset",
    sample_csv,
    "sample_customer_data.csv",
    "text/csv"
)

# --------------------------------------------------
# DATA OVERVIEW
# --------------------------------------------------

st.subheader("📁 Dataset Overview")

col1, col2 = st.columns(2)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

st.dataframe(df.head())

# --------------------------------------------------
# HANDLE MISSING VALUES
# --------------------------------------------------

numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

# --------------------------------------------------
# FEATURE SELECTION
# --------------------------------------------------

st.sidebar.header("🎯 Feature Selection")

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

if len(numeric_cols) < 2:
    st.error("Dataset must contain at least 2 numeric columns.")
    st.stop()

selected_features = st.sidebar.multiselect(
    "Select Features",
    numeric_cols,
    default=numeric_cols[:min(3, len(numeric_cols))]
)

if len(selected_features) < 2:
    st.warning("Please select at least 2 features.")
    st.stop()

X = df[selected_features]

# --------------------------------------------------
# SCALING
# --------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# --------------------------------------------------
# HYPERPARAMETERS
# --------------------------------------------------

st.sidebar.header("⚙ Hyperparameters")

n_clusters = st.sidebar.slider(
    "Number of Clusters",
    min_value=2,
    max_value=10,
    value=3
)

linkage_method = st.sidebar.selectbox(
    "Linkage Method",
    ["ward", "complete", "average", "single"]
)

if linkage_method == "ward":

    metric = "euclidean"

    st.sidebar.info(
        "Ward linkage requires Euclidean distance."
    )

else:

    metric = st.sidebar.selectbox(
        "Distance Metric",
        ["euclidean", "manhattan", "cosine"]
    )

# --------------------------------------------------
# DENDROGRAM
# --------------------------------------------------

st.subheader("🌳 Dendrogram")

try:

    fig_dendro = ff.create_dendrogram(
        X_scaled,
        linkagefun=lambda x: linkage(
            x,
            method=linkage_method
        )
    )

    fig_dendro.update_layout(
        width=1000,
        height=500
    )

    st.plotly_chart(
        fig_dendro,
        use_container_width=True
    )

except Exception as e:

    st.warning(
        f"Unable to generate dendrogram: {e}"
    )

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

model = AgglomerativeClustering(
    n_clusters=n_clusters,
    linkage=linkage_method,
    metric=metric
)

clusters = model.fit_predict(X_scaled)

# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

joblib.dump(
    {
        "model": model,
        "features": selected_features,
        "linkage": linkage_method,
        "metric": metric
    },
    "models/hierarchical_model.pkl"
)

# --------------------------------------------------
# ADD CLUSTERS
# --------------------------------------------------

df["Cluster"] = clusters

# --------------------------------------------------
# SAVE OUTPUT
# --------------------------------------------------

df.to_csv(
    "outputs/clustered_dataset.csv",
    index=False
)

# --------------------------------------------------
# SILHOUETTE SCORE
# --------------------------------------------------

score = silhouette_score(
    X_scaled,
    clusters
)

st.success(
    f"Silhouette Score: {score:.3f}"
)

# --------------------------------------------------
# CLUSTER DISTRIBUTION
# --------------------------------------------------

st.subheader("📊 Cluster Distribution")

cluster_count = (
    df["Cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_count.columns = [
    "Cluster",
    "Count"
]

fig_bar = px.bar(
    cluster_count,
    x="Cluster",
    y="Count",
    color="Cluster",
    title="Cluster Distribution"
)

st.plotly_chart(
    fig_bar,
    use_container_width=True
)

# --------------------------------------------------
# CLUSTER VISUALIZATION
# --------------------------------------------------

st.subheader("🎯 Cluster Visualization")

col1, col2 = st.columns(2)

with col1:
    x_axis = st.selectbox(
        "X Axis",
        selected_features,
        index=0
    )

with col2:
    y_axis = st.selectbox(
        "Y Axis",
        selected_features,
        index=min(1, len(selected_features)-1)
    )

fig_scatter = px.scatter(
    df,
    x=x_axis,
    y=y_axis,
    color=df["Cluster"].astype(str),
    hover_data=selected_features,
    title="Hierarchical Clustering Visualization"
)

st.plotly_chart(
    fig_scatter,
    use_container_width=True
)

# --------------------------------------------------
# CORRELATION HEATMAP
# --------------------------------------------------

st.subheader("🔥 Correlation Heatmap")

corr = df[selected_features].corr()

fig_heat = px.imshow(
    corr,
    text_auto=True,
    aspect="auto",
    title="Feature Correlation"
)

st.plotly_chart(
    fig_heat,
    use_container_width=True
)

# --------------------------------------------------
# CLUSTER INSIGHTS
# --------------------------------------------------

st.subheader("🧠 Cluster Insights")

summary = (
    df.groupby("Cluster")[selected_features]
    .agg(["mean", "min", "max"])
    .round(2)
)

st.dataframe(summary)

for cluster in sorted(df["Cluster"].unique()):

    st.markdown(f"### Cluster {cluster}")

    subset = df[df["Cluster"] == cluster]

    for feature in selected_features:

        avg = subset[feature].mean()

        st.write(
            f"Average {feature}: {avg:.2f}"
        )

# --------------------------------------------------
# DOWNLOAD RESULTS
# --------------------------------------------------

st.subheader("⬇ Download Clustered Dataset")

csv = df.to_csv(index=False)

st.download_button(
    "Download Results",
    csv,
    "clustered_dataset.csv",
    "text/csv"
)

# --------------------------------------------------
# STATUS
# --------------------------------------------------

st.success(
    "Model saved in models/hierarchical_model.pkl"
)

st.success(
    "Results saved in outputs/clustered_dataset.csv"
)
