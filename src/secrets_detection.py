import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
import joblib

# Load data
df = pd.read_csv('data/commits.csv')

# Combine text fields
df['text'] = df['commit_message'] + " " + df['code_snippet']

# Features and target
X = df['text']
y = df['contains_secret']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF vectorization
tfidf = TfidfVectorizer(max_features=500)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_vec, y_train)

# Predictions
y_pred = rf.predict(X_test_vec)

# Evaluation
print(classification_report(y_test, y_pred))

# Save model and vectorizer
joblib.dump(rf, 'models/rf_secrets.joblib')
joblib.dump(tfidf, 'models/tfidf_vectorizer.joblib')

# Generate alerts
df['predicted'] = rf.predict(tfidf.transform(df['text']))
alerts = df[df['predicted'] == 1]
alerts.to_csv('outputs/secrets_alerts.csv', index=False)
print("Secrets alerts saved to outputs/secrets_alerts.csv")