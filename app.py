# app.py
import streamlit as st
import pandas as pd
import os
from prophet import Prophet
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CI_PATH = os.path.join(BASE_DIR, "outputs", "ci_alerts.csv")
SECRETS_PATH = os.path.join(BASE_DIR, "outputs", "secrets_alerts.csv")
COMMITS_PATH = os.path.join(BASE_DIR, "outputs", "commits.csv")

# -------------------------------
# Load CSV function
# -------------------------------
def load_csv(path):
    if not os.path.exists(path):
        st.warning(f"CSV file not found: {path}")
        return None
    return pd.read_csv(path)

df_ci = load_csv(CI_PATH)
df_secrets = load_csv(SECRETS_PATH)
df_commits = load_csv(COMMITS_PATH)

# -------------------------------
# Streamlit App
# -------------------------------
st.title("AI DevOps Security Dashboard")

# -------------------------------
# Show raw data
# -------------------------------
if df_ci is not None:
    st.subheader("CI Alerts Data")
    st.dataframe(df_ci)

if df_secrets is not None:
    st.subheader("Secrets Alerts Data")
    st.dataframe(df_secrets)

if df_commits is not None:
    st.subheader("Commit History Data")
    st.dataframe(df_commits)

# -------------------------------
# CI/CD Forecast
# -------------------------------
if df_ci is not None and 'timestamp' in df_ci.columns:
    df_ci['timestamp'] = pd.to_datetime(df_ci['timestamp'], errors='coerce')
    df_ci = df_ci.dropna(subset=['timestamp'])
    df_ci['task_name_length'] = df_ci['task_name'].astype(str).str.len()
    df_ci['stage_name_length'] = df_ci['stage_name'].astype(str).str.len()
    ci_daily = df_ci.groupby(df_ci['timestamp'].dt.date).agg({
        'task_name_length':'sum',
        'stage_name_length':'sum'
    }).reset_index().rename(columns={'timestamp':'date'})
    ci_daily['date'] = pd.to_datetime(ci_daily['date'])
    
    target_col = st.selectbox("Select CI numeric column to forecast", ['task_name_length','stage_name_length'])
    
    df_prophet = ci_daily[['date', target_col]].rename(columns={'date':'ds', target_col:'y'})
    df_prophet['ds'] = df_prophet['ds'].dt.tz_localize(None)
    
    if len(df_prophet) >= 2:
        model = Prophet(daily_seasonality=True)
        model.fit(df_prophet)
        future = model.make_future_dataframe(periods=30)
        forecast = model.predict(future)
        st.subheader(f"CI Alerts Forecast for '{target_col}'")
        fig1 = model.plot(forecast)
        st.pyplot(fig1)
        st.subheader(f"CI Forecast Components")
        fig2 = model.plot_components(forecast)
        st.pyplot(fig2)

# -------------------------------
# Secrets Alerts Forecast
# -------------------------------
if df_secrets is not None and 'severity' in df_secrets.columns:
    severities = sorted(df_secrets['severity'].dropna().unique().tolist())
    selected_severity = st.selectbox("Filter Secrets Alerts by Severity", severities)
    df_secrets_filtered = df_secrets[df_secrets['severity'] == selected_severity]
    
    # Example numeric column
    if 'task_name' in df_secrets_filtered.columns:
        df_secrets_filtered['task_name_length'] = df_secrets_filtered['task_name'].astype(str).str.len()
        df_secrets_filtered['date'] = pd.to_datetime(df_secrets_filtered['timestamp'], errors='coerce')
        df_secrets_daily = df_secrets_filtered.groupby(df_secrets_filtered['date'].dt.date).agg({'task_name_length':'sum'}).reset_index().rename(columns={'date':'ds','task_name_length':'y'})
        df_secrets_daily['ds'] = pd.to_datetime(df_secrets_daily['ds'])
        if len(df_secrets_daily) >= 2:
            model = Prophet(daily_seasonality=True)
            model.fit(df_secrets_daily)
            future = model.make_future_dataframe(periods=30)
            forecast = model.predict(future)
            st.subheader(f"Secrets Alerts Forecast for '{selected_severity}'")
            fig = model.plot(forecast)
            st.pyplot(fig)
            st.subheader("Secrets Forecast Components")
            fig2 = model.plot_components(forecast)
            st.pyplot(fig2)

# -------------------------------
# Commit Anomaly Detection
# -------------------------------
if df_commits is not None and 'commit_hour' in df_commits.columns:
    df_commits['msg_length'] = df_commits['message'].astype(str).apply(len) if 'message' in df_commits.columns else 0
    features = []
    for col in ['files_changed','insertions','deletions','commit_hour','msg_length']:
        if col in df_commits.columns:
            features.append(col)
    if features:
        X = df_commits[features].fillna(0)
        model = IsolationForest(contamination=0.05, random_state=42)
        df_commits['anomaly'] = model.fit_predict(X)
        st.subheader("Commit Anomalies (Suspicious Activity)")
        st.dataframe(df_commits)
        st.subheader("Anomalies Graph")
        plt.figure(figsize=(10,5))
        plt.plot(df_commits.index, df_commits['msg_length'], 'b-', label='Message Length')
        plt.scatter(df_commits.index[df_commits['anomaly']==-1], df_commits['msg_length'][df_commits['anomaly']==-1], color='r', label='Anomaly')
        plt.legend()
        st.pyplot(plt)