# commit_anomaly.py
import streamlit as st
import pandas as pd
import os
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

st.title("🔍 Suspicious Commit Activity Detector")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COMMITS_PATH = os.path.join(BASE_DIR, "outputs", "commits.csv")

# -------------------------------
# Load commits CSV
# -------------------------------
def load_commits(path):
    if not os.path.exists(path):
        st.warning(f"Commits file not found: {path}")
        return None
    df = pd.read_csv(path)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    return df

df = load_commits(COMMITS_PATH)

if df is not None:
    st.subheader("Commits Data")
    st.dataframe(df.head())

    # -------------------------------
    # Feature Engineering
    # -------------------------------
    df['commit_hour'] = df['timestamp'].dt.hour
    df['msg_length'] = df['commit_message'].astype(str).str.len()

    features = df[['files_changed', 'insertions', 'deletions', 'commit_hour', 'msg_length']].fillna(0)

    # -------------------------------
    # Train Isolation Forest
    # -------------------------------
    model = IsolationForest(contamination=0.05, random_state=42)
    df['anomaly'] = model.fit_predict(features)
    df['is_suspicious'] = df['anomaly'].apply(lambda x: 'Yes' if x == -1 else 'No')

    st.subheader("Detected Suspicious Commits")
    st.dataframe(df[df['is_suspicious'] == 'Yes'])

    # -------------------------------
    # Visualize anomalies
    # -------------------------------
    st.subheader("📊 Commit Frequency Over Time")
    daily_commits = df.groupby(df['timestamp'].dt.date).size()
    plt.figure(figsize=(10, 5))
    plt.plot(daily_commits.index, daily_commits.values, label='Commits per Day')
    plt.scatter(
        df[df['is_suspicious'] == 'Yes']['timestamp'],
        [daily_commits.mean()] * len(df[df['is_suspicious'] == 'Yes']),
        color='red',
        label='Anomalies'
    )
    plt.legend()
    plt.xlabel("Date")
    plt.ylabel("Commits")
    plt.title("Commit Activity with Anomalies Highlighted")
    st.pyplot(plt)
else:
    st.warning("Please provide commits.csv with commit data.")