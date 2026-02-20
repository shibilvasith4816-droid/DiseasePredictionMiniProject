# train_model.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load training data
train_df = pd.read_csv("Training.csv")

# Features (symptoms) and target (disease)
X = train_df.drop("prognosis", axis=1)
y = train_df["prognosis"]

# Split into train & validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Validation
y_pred = model.predict(X_val)
acc = accuracy_score(y_val, y_pred)
print(f"Validation Accuracy: {acc*100:.2f}%")

# Save model
with open("disease_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as disease_model.pkl")
