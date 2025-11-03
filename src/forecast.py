import streamlit as st
import pandas as pd
import os
from prophet import Prophet
import matplotlib.pyplot as plt

# -------------------------------
# Project Paths
# -------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CI_PATH = os.path.join(BASE_DIR, "outputs", "ci_alerts.csv")
SECRETS_PATH = os.path.join(BASE_DIR, "outputs", "secrets_alerts.csv")

# -------------------------------
# Streamlit App Title
# -------------------------------
st.title("CI & Secrets Alerts Forecasting Dashboard")

# -------------------------------
# Load CSV Data
# -------------------------------
def load_csv(path):
    if not os.path.exists(path):
        st.warning(f"CSV file not found: {path}")
        return None
    return pd.read_csv(path)

df_ci = load_csv(CI_PATH)
df_secrets = load_csv(SECRETS_PATH)

# -------------------------------
# Display raw data
# -------------------------------
if df_ci is not None:
    st.subheader("CI Alerts Data")
    st.dataframe(df_ci)

if df_secrets is not None:
    st.subheader("Secrets Alerts Data")
    st.dataframe(df_secrets)

# -------------------------------
# Preprocess CI Data
# -------------------------------
if df_ci is not None:
    if 'timestamp' in df_ci.columns:
        df_ci['timestamp'] = pd.to_datetime(df_ci['timestamp'], errors='coerce')
        df_ci = df_ci.dropna(subset=['timestamp'])

        # Add numeric features
        df_ci['task_name_length'] = df_ci['task_name'].astype(str).str.len()
        df_ci['stage_name_length'] = df_ci['stage_name'].astype(str).str.len()

        ci_daily = df_ci.groupby(df_ci['timestamp'].dt.date).agg({
            'task_name_length': 'sum',
            'stage_name_length': 'sum'
        }).reset_index().rename(columns={'timestamp': 'date'})
        ci_daily['date'] = pd.to_datetime(ci_daily['date'])
    else:
        st.warning("No 'timestamp' column found in CI Alerts data.")
        ci_daily = None
else:
    ci_daily = None

# -------------------------------
# Preprocess Secrets Data
# -------------------------------
if df_secrets is not None:
    if 'timestamp' in df_secrets.columns:
        df_secrets['timestamp'] = pd.to_datetime(df_secrets['timestamp'], errors='coerce')
        df_secrets = df_secrets.dropna(subset=['timestamp'])

        # Convert categorical severity into numeric score
        if 'severity' in df_secrets.columns:
            severity_map = {'LOW': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 4}
            df_secrets['severity_score'] = df_secrets['severity'].map(severity_map).fillna(0)
        else:
            df_secrets['severity_score'] = 1  # fallback

        # Aggregate daily alerts
        secrets_daily = df_secrets.groupby(df_secrets['timestamp'].dt.date).agg({
            'severity_score': 'sum'
        }).reset_index().rename(columns={'timestamp': 'date'})
        secrets_daily['date'] = pd.to_datetime(secrets_daily['date'])
    else:
        st.warning("No 'timestamp' column found in Secrets Alerts data.")
        secrets_daily = None
else:
    secrets_daily = None

# -------------------------------
# Forecasting Function
# -------------------------------
def run_forecast(df, target_col, df_name="Data", date_col='date'):
    if df is None or target_col is None:
        st.info(f"Skipping forecasting for {df_name}")
        return

    df_prophet = df[[date_col, target_col]].rename(columns={date_col: 'ds', target_col: 'y'})
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], errors='coerce')
    df_prophet['ds'] = df_prophet['ds'].dt.tz_localize(None)
    df_prophet = df_prophet.dropna(subset=['ds', 'y'])

    if len(df_prophet) < 2:
        st.warning(f"{df_name} does not have enough valid data for forecasting.")
        return

    model = Prophet(daily_seasonality=True)
    model.fit(df_prophet)

    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    st.subheader(f"{df_name} Forecast Plot for '{target_col}'")
    fig1 = model.plot(forecast)
    st.pyplot(fig1)

    st.subheader(f"{df_name} Forecast Components")
    fig2 = model.plot_components(forecast)
    st.pyplot(fig2)

    st.subheader(f"{df_name} Forecast Data Table")
    st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']])

# -------------------------------
# CI Forecast Section
# -------------------------------
if ci_daily is not None:
    st.header("🔹 CI Alerts Forecasting")
    numeric_cols = ['task_name_length', 'stage_name_length']
    target_col = st.selectbox("Select CI numeric column to forecast", numeric_cols)
    run_forecast(ci_daily, target_col, "CI Alerts")

# -------------------------------
# Secrets Forecast Section (with filter)
# -------------------------------
if df_secrets is not None:
    st.header("🔹 Secrets Alerts Forecasting")

    # Severity filter dropdown
    severities = sorted(df_secrets['severity'].dropna().unique().tolist())
    severities.insert(0, "ALL")
    selected_severity = st.selectbox("Filter by severity level", severities)

    # Apply filter
    if selected_severity != "ALL":
        filtered = df_secrets[df_secrets['severity'] == selected_severity]
    else:
        filtered = df_secrets.copy()

    # Aggregate after filtering
    if not filtered.empty:
        filtered_daily = filtered.groupby(filtered['timestamp'].dt.date).agg({
            'severity_score': 'sum'
        }).reset_index().rename(columns={'timestamp': 'date'})
        filtered_daily['date'] = pd.to_datetime(filtered_daily['date'])

        run_forecast(filtered_daily, 'severity_score', f"Secrets Alerts ({selected_severity})")
    else:
        st.warning(f"No data available for severity: {selected_severity}")