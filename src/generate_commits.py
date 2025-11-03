# generate_commits_csv.py
import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import os

# -------------------------------
# Setup
# -------------------------------
fake = Faker()
NUM_COMMITS = 500  # number of commits to generate
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../outputs/commits.csv")

# -------------------------------
# Generate commit data
# -------------------------------
authors = [fake.name() for _ in range(10)]
files = [f"file_{i}.py" for i in range(20)]

data = []
start_date = datetime.now() - timedelta(days=90)

for _ in range(NUM_COMMITS):
    timestamp = start_date + timedelta(days=random.randint(0, 90),
                                       hours=random.randint(0, 23),
                                       minutes=random.randint(0, 59))
    author = random.choice(authors)
    commit_message = fake.sentence(nb_words=random.randint(3, 15))
    files_changed = random.randint(1, 5)
    insertions = random.randint(0, 200)
    deletions = random.randint(0, 100)
    
    data.append([
        timestamp, author, commit_message, files_changed, insertions, deletions
    ])

# -------------------------------
# Create DataFrame
# -------------------------------
df = pd.DataFrame(data, columns=[
    "timestamp", "author", "commit_message", "files_changed", "insertions", "deletions"
])

# Add additional features used by your anomaly detector
df['commit_hour'] = pd.to_datetime(df['timestamp']).dt.hour
df['msg_length'] = df['commit_message'].str.len()

# -------------------------------
# Save to CSV
# -------------------------------
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f"Generated commits CSV saved to: {OUTPUT_PATH}")