import streamlit as st
import pandas as pd
import os
from sklearn.ensemble import IsolationForest
from prophet import Prophet
import matplotlib.pyplot as plt

# -------------------------------
# Configuration
# -------------------------------
st.set_page_config(
    page_title="DevOps Security Dashboard",
    page_icon="🔒",
    layout="wide"
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COMMITS_PATH = os.path.join(BASE_DIR, "outputs", "commits.csv")
CI_PATH = os.path.join(BASE_DIR, "outputs", "ci_alerts.csv")
SECRETS_PATH = os.path.join(BASE_DIR, "outputs", "secrets_alerts.csv")

# -------------------------------
# Helper Functions
# -------------------------------
def load_csv(path):
    """Load CSV file with error handling"""
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)

# -------------------------------
# Main Title
# -------------------------------
st.title("🔒 DevOps Security Monitoring Dashboard")
st.markdown("---")

# -------------------------------
# Sidebar Navigation
# -------------------------------
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Select Analysis Type",
    ["🔍 Commit Anomaly Detection", "📈 CI Alerts Forecasting", "🔐 Secrets Alerts Forecasting"]
)

st.sidebar.markdown("---")
st.sidebar.info("This dashboard provides comprehensive security monitoring for your DevOps pipeline.")

# ===============================
# PAGE 1: COMMIT ANOMALY DETECTION
# ===============================
if page == "🔍 Commit Anomaly Detection":
    st.header("🔍 Suspicious Commit Activity Detector")
    
    df = load_csv(COMMITS_PATH)
    
    if df is not None:
        # Display available columns for debugging
        with st.expander("📋 Available Columns"):
            st.write(df.columns.tolist())
        
        # Show raw data
        st.subheader("Commits Data Preview")
        st.dataframe(df.head(10))
        
        # -------------------------------
        # Feature Engineering
        # -------------------------------
        # Handle timestamp
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df['commit_hour'] = df['timestamp'].dt.hour.fillna(0).astype(int)
        else:
            st.warning("No timestamp column found. Using default value of 0.")
            df['commit_hour'] = 0
        
        # Handle message length
        if 'commit_message' in df.columns:
            df['msg_length'] = df['commit_message'].astype(str).str.len()
        elif 'message' in df.columns:
            df['msg_length'] = df['message'].astype(str).str.len()
        else:
            st.warning("No message column found. Using default value of 0.")
            df['msg_length'] = 0
        
        # Handle numeric columns
        for col in ['files_changed', 'insertions', 'deletions']:
            if col not in df.columns:
                st.warning(f"Column '{col}' not found. Using default value of 0.")
                df[col] = 0
        
        # -------------------------------
        # Anomaly Detection
        # -------------------------------
        features = df[['files_changed', 'insertions', 'deletions', 'commit_hour', 'msg_length']].fillna(0)
        
        model = IsolationForest(contamination=0.05, random_state=42)
        df['anomaly'] = model.fit_predict(features)
        df['is_suspicious'] = df['anomaly'].apply(lambda x: 'Yes' if x == -1 else 'No')
        
        # -------------------------------
        # Results Display
        # -------------------------------
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Commits", len(df))
        with col2:
            suspicious_count = (df['is_suspicious'] == 'Yes').sum()
            st.metric("Suspicious Commits", suspicious_count)
        with col3:
            suspicious_pct = (suspicious_count / len(df) * 100) if len(df) > 0 else 0
            st.metric("Anomaly Rate", f"{suspicious_pct:.1f}%")
        
        st.subheader("🚨 Detected Suspicious Commits")
        suspicious_df = df[df['is_suspicious'] == 'Yes']
        
        if not suspicious_df.empty:
            display_cols = ['is_suspicious', 'timestamp', 'commit_hour', 'msg_length', 
                          'files_changed', 'insertions', 'deletions']
            display_cols = [col for col in display_cols if col in df.columns]
            st.dataframe(suspicious_df[display_cols])
        else:
            st.success("No suspicious commits detected!")
        
        # -------------------------------
        # Visualizations
        # -------------------------------
        st.subheader("📊 Commit Analysis Visualizations")
        
        tab1, tab2 = st.tabs(["Message Length Analysis", "Commit Frequency"])
        
        with tab1:
            fig1, ax1 = plt.subplots(figsize=(12, 5))
            normal = df[df['is_suspicious'] == 'No']
            anomaly = df[df['is_suspicious'] == 'Yes']
            ax1.scatter(normal.index, normal['msg_length'], c='green', label='Normal', alpha=0.6, s=50)
            ax1.scatter(anomaly.index, anomaly['msg_length'], c='red', label='Suspicious', s=100, alpha=0.8)
            ax1.set_xlabel("Commit Index")
            ax1.set_ylabel("Commit Message Length")
            ax1.set_title("Commit Message Length with Anomalies Highlighted")
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            st.pyplot(fig1)
        
        with tab2:
            if 'timestamp' in df.columns:
                fig2, ax2 = plt.subplots(figsize=(12, 5))
                daily_commits = df.groupby(df['timestamp'].dt.date).size()
                ax2.plot(daily_commits.index, daily_commits.values, label='Commits per Day', marker='o')
                
                if not suspicious_df.empty and 'timestamp' in suspicious_df.columns:
                    anomaly_dates = suspicious_df['timestamp'].dt.date
                    anomaly_counts = [daily_commits[date] if date in daily_commits.index else 0 for date in anomaly_dates]
                    ax2.scatter(anomaly_dates, anomaly_counts, color='red', s=100, 
                              label='Days with Anomalies', zorder=5)
                
                ax2.set_xlabel("Date")
                ax2.set_ylabel("Number of Commits")
                ax2.set_title("Commit Activity Over Time")
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                st.pyplot(fig2)
            else:
                st.info("Timestamp data not available for frequency analysis")
    
    else:
        st.error(f"❌ Could not load commits data from: {COMMITS_PATH}")
        st.info("Please ensure the commits.csv file exists in the outputs directory.")

# ===============================
# PAGE 2: CI ALERTS FORECASTING
# ===============================
elif page == "📈 CI Alerts Forecasting":
    st.header("📈 CI Alerts Forecasting")
    
    df_ci = load_csv(CI_PATH)
    
    if df_ci is not None:
        st.subheader("CI Alerts Data Preview")
        st.dataframe(df_ci.head(10))
        
        # -------------------------------
        # Preprocess CI Data
        # -------------------------------
        if 'timestamp' in df_ci.columns:
            df_ci['timestamp'] = pd.to_datetime(df_ci['timestamp'], errors='coerce')
            df_ci = df_ci.dropna(subset=['timestamp'])
            
            # Add numeric features
            if 'task_name' in df_ci.columns:
                df_ci['task_name_length'] = df_ci['task_name'].astype(str).str.len()
            else:
                df_ci['task_name_length'] = 0
                
            if 'stage_name' in df_ci.columns:
                df_ci['stage_name_length'] = df_ci['stage_name'].astype(str).str.len()
            else:
                df_ci['stage_name_length'] = 0
            
            ci_daily = df_ci.groupby(df_ci['timestamp'].dt.date).agg({
                'task_name_length': 'sum',
                'stage_name_length': 'sum'
            }).reset_index().rename(columns={'timestamp': 'date'})
            ci_daily['date'] = pd.to_datetime(ci_daily['date'])
            
            # -------------------------------
            # Forecasting
            # -------------------------------
            st.subheader("🔮 Select Feature to Forecast")
            numeric_cols = ['task_name_length', 'stage_name_length']
            target_col = st.selectbox("Select metric to forecast", numeric_cols)
            
            if st.button("Generate Forecast", key="ci_forecast"):
                df_prophet = ci_daily[['date', target_col]].rename(columns={'date': 'ds', target_col: 'y'})
                df_prophet['ds'] = df_prophet['ds'].dt.tz_localize(None)
                df_prophet = df_prophet.dropna(subset=['ds', 'y'])
                
                if len(df_prophet) >= 2:
                    model = Prophet(daily_seasonality=True)
                    model.fit(df_prophet)
                    
                    future = model.make_future_dataframe(periods=30)
                    forecast = model.predict(future)
                    
                    st.subheader(f"📊 Forecast Plot for '{target_col}'")
                    fig1 = model.plot(forecast)
                    st.pyplot(fig1)
                    
                    st.subheader(f"📈 Forecast Components")
                    fig2 = model.plot_components(forecast)
                    st.pyplot(fig2)
                    
                    st.subheader(f"📋 Forecast Data Table")
                    st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(30))
                else:
                    st.warning("Not enough data for forecasting. Need at least 2 data points.")
        else:
            st.warning("No 'timestamp' column found in CI Alerts data.")
    else:
        st.error(f"❌ Could not load CI alerts data from: {CI_PATH}")
        st.info("Please ensure the ci_alerts.csv file exists in the outputs directory.")

# ===============================
# PAGE 3: SECRETS ALERTS FORECASTING
# ===============================
elif page == "🔐 Secrets Alerts Forecasting":
    st.header("🔐 Secrets Alerts Forecasting")
    
    df_secrets = load_csv(SECRETS_PATH)
    
    if df_secrets is not None:
        st.subheader("Secrets Alerts Data Preview")
        st.dataframe(df_secrets.head(10))
        
        # -------------------------------
        # Preprocess Secrets Data
        # -------------------------------
        if 'timestamp' in df_secrets.columns:
            df_secrets['timestamp'] = pd.to_datetime(df_secrets['timestamp'], errors='coerce')
            df_secrets = df_secrets.dropna(subset=['timestamp'])
            
            # Convert categorical severity into numeric score
            if 'severity' in df_secrets.columns:
                severity_map = {'LOW': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 4}
                df_secrets['severity_score'] = df_secrets['severity'].map(severity_map).fillna(0)
            else:
                st.warning("No 'severity' column found. Using default score.")
                df_secrets['severity_score'] = 1
            
            # -------------------------------
            # Severity Filter
            # -------------------------------
            st.subheader("🔍 Filter by Severity")
            severities = ["ALL"]
            if 'severity' in df_secrets.columns:
                severities.extend(sorted(df_secrets['severity'].dropna().unique().tolist()))
            selected_severity = st.selectbox("Select severity level", severities)
            
            # Apply filter
            if selected_severity != "ALL":
                filtered = df_secrets[df_secrets['severity'] == selected_severity]
            else:
                filtered = df_secrets.copy()
            
            if not filtered.empty:
                # Aggregate daily alerts
                filtered_daily = filtered.groupby(filtered['timestamp'].dt.date).agg({
                    'severity_score': 'sum'
                }).reset_index().rename(columns={'timestamp': 'date'})
                filtered_daily['date'] = pd.to_datetime(filtered_daily['date'])
                
                # Display stats
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Alerts", len(filtered))
                with col2:
                    avg_score = filtered['severity_score'].mean()
                    st.metric("Avg Severity Score", f"{avg_score:.2f}")
                with col3:
                    st.metric("Days with Alerts", len(filtered_daily))
                
                # -------------------------------
                # Forecasting
                # -------------------------------
                if st.button("Generate Forecast", key="secrets_forecast"):
                    df_prophet = filtered_daily[['date', 'severity_score']].rename(
                        columns={'date': 'ds', 'severity_score': 'y'}
                    )
                    df_prophet['ds'] = df_prophet['ds'].dt.tz_localize(None)
                    df_prophet = df_prophet.dropna(subset=['ds', 'y'])
                    
                    if len(df_prophet) >= 2:
                        model = Prophet(daily_seasonality=True)
                        model.fit(df_prophet)
                        
                        future = model.make_future_dataframe(periods=30)
                        forecast = model.predict(future)
                        
                        st.subheader(f"📊 Forecast Plot ({selected_severity})")
                        fig1 = model.plot(forecast)
                        st.pyplot(fig1)
                        
                        st.subheader(f"📈 Forecast Components")
                        fig2 = model.plot_components(forecast)
                        st.pyplot(fig2)
                        
                        st.subheader(f"📋 Forecast Data Table")
                        st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(30))
                    else:
                        st.warning("Not enough data for forecasting. Need at least 2 data points.")
            else:
                st.warning(f"No data available for severity: {selected_severity}")
        else:
            st.warning("No 'timestamp' column found in Secrets Alerts data.")
    else:
        st.error(f"❌ Could not load secrets alerts data from: {SECRETS_PATH}")
        st.info("Please ensure the secrets_alerts.csv file exists in the outputs directory.")

# -------------------------------
# Footer
# -------------------------------
st.sidebar.markdown("---")
st.sidebar.markdown("### 📁 Data Sources")
st.sidebar.text(f"Commits: {os.path.basename(COMMITS_PATH)}")
st.sidebar.text(f"CI Alerts: {os.path.basename(CI_PATH)}")
st.sidebar.text(f"Secrets: {os.path.basename(SECRETS_PATH)}")
