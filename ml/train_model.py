import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib
import os

# Load dataset
BASE_DIR = os.path.dirname(__file__)
csv_path = os.path.join(BASE_DIR, "StudentsPerformance.csv")

df = pd.read_csv(csv_path)

# Create internal marks as average
df["internal_marks"] = (
    df["math score"] +
    df["reading score"] +
    df["writing score"]
) / 3

# Simulate attendance and study hours
np.random.seed(42)
df["attendance"] = np.random.randint(50, 100, size=len(df))
df["study_hours"] = np.random.randint(1, 8, size=len(df))

# Create result column (Pass / Fail)
df["result"] = df["internal_marks"].apply(lambda x: 1 if x >= 50 else 0)

# Features & target
X = df[["attendance", "study_hours", "internal_marks"]]
y = df["result"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
model_path = os.path.join(BASE_DIR, "student_model.pkl")
joblib.dump(model, model_path)

print("✅ Model trained successfully using Kaggle dataset")
