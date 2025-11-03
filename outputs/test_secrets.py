import pandas as pd

df_secrets = pd.read_csv("outputs/secrets_alerts.csv")

# Replace 'your_target_column' with the actual column name
target_col = 'secret_alert_count'  # example
print(df_secrets[['timestamp', target_col]].dropna())