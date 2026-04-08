import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import euclidean_distances
import matplotlib.pyplot as plt

st.set_page_config(page_title="SentinelNet", layout="wide")

# =========================
# LOAD MODELS
# =========================
iso_model = joblib.load("iso_model.pkl")
ocsvm_model = joblib.load("ocsvm_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
feature_columns = joblib.load("feature_columns.pkl")

iso_threshold = np.load("iso_threshold.npy")
ocsvm_threshold = np.load("ocsvm_threshold.npy")
dbscan_threshold = np.load("dbscan_threshold.npy")
ensemble_threshold = np.load("ensemble_threshold.npy")
cluster_center = np.load("cluster_center.npy")

# =========================
# HEADER
# =========================
st.markdown("<h1 style='text-align:center;'>🚀 SentinelNet Intrusion Detection Dashboard</h1>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📂 Upload CSV File", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head(4), height=180)

    if 'label' in df.columns:
        df = df.drop('label', axis=1)

    total_rows = len(df)

    st.subheader("🎯 Select Data Range")

    start, end = st.slider("Select rows", 0, total_rows, (0, min(100, total_rows)))

    selected_data = df.iloc[start:end]

    st.dataframe(selected_data.head(4), height=180)

    if st.button("🚀 Analyze Data"):

        try:
            # =========================
            # PREPROCESSING
            # =========================
            data = selected_data.copy()
            data.columns = data.columns.astype(str)
            data = data.apply(pd.to_numeric, errors='coerce')
            data = data.replace([np.inf, -np.inf], np.nan).fillna(0)

            if all(col.isdigit() for col in data.columns):
                data.columns = feature_columns[:len(data.columns)]

            for col in feature_columns:
                if col not in data.columns:
                    data[col] = 0

            data = data.reindex(columns=feature_columns, fill_value=0)
            data_array = data.values

            # =========================
            # SCALING + PCA
            # =========================
            data_scaled = scaler.transform(data_array)
            data_pca = pca.transform(data_scaled)

            # =========================
            # MODEL PREDICTIONS
            # =========================
            iso_scores = iso_model.decision_function(data_pca)
            y_iso = (iso_scores < iso_threshold).astype(int)

            ocsvm_scores = ocsvm_model.decision_function(data_pca)
            y_ocsvm = (ocsvm_scores < ocsvm_threshold).astype(int)

            distances = euclidean_distances(data_pca, cluster_center)
            y_dbscan = (distances > dbscan_threshold).astype(int).flatten()

            # =========================
            # ENSEMBLE
            # =========================
            w_iso, w_ocsvm, w_dbscan = 0.4, 0.4, 0.2

            score = (
                w_iso * y_iso +
                w_ocsvm * y_ocsvm +
                w_dbscan * y_dbscan
            ) / (w_iso + w_ocsvm + w_dbscan)

            y_pred = (score >= ensemble_threshold).astype(int)

            # =========================
            # RESULTS
            # =========================
            attack_count = int(np.sum(y_pred))
            normal_count = int(len(y_pred) - attack_count)
            attack_rate = (attack_count / len(y_pred)) * 100

            st.subheader("📊 Results Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Rows", len(y_pred))
            col2.metric("Attacks", attack_count)
            col3.metric("Normal", normal_count)
            col4.metric("Attack Rate %", round(attack_rate, 2))

            # =========================
            # ALERT
            # =========================
            if attack_rate > 70:
                st.error("🚨 HIGH RISK: Network under attack!🚨")
            elif attack_rate > 30:
                st.warning("⚠️ MEDIUM RISK: Suspicious activity detected")
            else:
                st.success("✅ LOW RISK: Network is safe")

            
            
            # =========================
            # 📊 MODEL EVALUATION (VERY SMALL)
            # =========================
            st.subheader("📊 Model Evaluation")

            models = ["ISO", "OCSVM", "DBSCAN"]
            values = [np.sum(y_iso), np.sum(y_ocsvm), np.sum(y_dbscan)]

            fig2, ax2 = plt.subplots(figsize=(3, 1.8), dpi=80)
            ax2.bar(models, values)
            ax2.set_title("Model Output", fontsize=8)
            ax2.tick_params(labelsize=6)
            plt.tight_layout()
            st.pyplot(fig2)
            
            
            
            # =========================
            # 📉 ATTACK TREND (VERY SMALL)
            # =========================
            st.subheader("📉 Attack Trend")

            fig1, ax1 = plt.subplots(figsize=(3, 1.8), dpi=80)
            ax1.plot(y_pred[:50], marker='o')
            ax1.set_title("Trend", fontsize=8)
            ax1.tick_params(labelsize=6)
            plt.tight_layout()
            st.pyplot(fig1)

            

            # =========================
            # 📊 TRAFFIC COMPARISON (VERY SMALL)
            # =========================
            st.subheader("📈 Traffic Comparison")

            fig3, ax3 = plt.subplots(figsize=(3, 1.8), dpi=80)
            ax3.bar(['Normal', 'Attack'], [normal_count, attack_count])
            ax3.set_title("Traffic", fontsize=8)
            ax3.tick_params(labelsize=6)
            plt.tight_layout()
            st.pyplot(fig3)

        except Exception as e:
            st.error(f"❌ Error occurred: {e}")