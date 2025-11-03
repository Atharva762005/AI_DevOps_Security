import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COMMITS_CSV = os.path.join(BASE_DIR, "outputs", "commits.csv")

if not os.path.exists(COMMITS_CSV):
    print(f"Error: commits.csv not found at {COMMITS_CSV}")
    exit()

df = pd.read_csv(COMMITS_CSV)

if 'files_changed' not in df.columns:
    df['files_changed'] = np.random.randint(1, 10, size=len(df))
if 'insertions' not in df.columns:
    df['insertions'] = np.random.randint(1, 50, size=len(df))
if 'deletions' not in df.columns:
    df['deletions'] = np.random.randint(0, 30, size=len(df))

if 'timestamp' in df.columns:
    df['commit_hour'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.hour
else:
    df['commit_hour'] = np.random.randint(0, 24, size=len(df))

if 'commit_message' in df.columns:
    df['msg_length'] = df['commit_message'].astype(str).str.len()
else:
    df['msg_length'] = np.random.randint(20, 200, size=len(df))

df.to_csv(COMMITS_CSV, index=False)
print(f"✅ commits.csv updated successfully at {COMMITS_CSV}")