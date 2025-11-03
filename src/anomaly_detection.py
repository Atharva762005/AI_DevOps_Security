import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 1️⃣ Load CI/CD logs
df_ci = pd.read_csv('../data/ci_cd_logs.csv')
print("CI/CD logs loaded:")
print(df_ci.head())
print("Columns in CSV:", df_ci.columns.tolist())

# 2️⃣ Create synthetic numerical features
df_ci['status_flag'] = df_ci['status'].apply(lambda x: 0 if str(x).lower() == 'success' else 1)
df_ci['task_name_length'] = df_ci['task_name'].apply(lambda x: len(str(x)))
df_ci['stage_name_length'] = df_ci['stage_name'].apply(lambda x: len(str(x)))

features = ['status_flag', 'task_name_length', 'stage_name_length']
X = df_ci[features]

# 3️⃣ Train Isolation Forest
iso_forest = IsolationForest(contamination=0.1, random_state=42)
iso_forest.fit(X)

df_ci['anomaly'] = iso_forest.predict(X)
df_ci['anomaly'] = df_ci['anomaly'].apply(lambda x: 1 if x == -1 else 0)

# 4️⃣ Save alerts
alerts = df_ci[df_ci['anomaly'] == 1]
alerts.to_csv('../outputs/ci_alerts.csv', index=False)
print(f"{len(alerts)} anomalies detected. Alerts saved to ../outputs/ci_alerts.csv")

# 5️⃣ Save trained model
joblib.dump(iso_forest, '../models/isolation_forest_ci.joblib')
print("Isolation Forest model saved to ../models/isolation_forest_ci.joblib")

# 6️⃣ Optional: visualize anomalies
plt.figure(figsize=(10,6))
sns.scatterplot(data=df_ci, x='task_name_length', y='stage_name_length', hue='anomaly', palette={0:'green',1:'red'})
plt.title("CI/CD Pipeline Anomaly Detection")
plt.xlabel("Task Name Length")
plt.ylabel("Stage Name Length")
plt.show()