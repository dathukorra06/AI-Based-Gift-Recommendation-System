import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os

# Ensure model directory exists
os.makedirs("model", exist_ok=True)

# Load dataset
df = pd.read_csv("data/gifts.csv")

# Select features
features = df[["occasion", "gender", "age_group", "interest", "budget"]]

# One-Hot Encoding (handle unknown categories by ignoring them)
encoder = OneHotEncoder(handle_unknown='ignore')
encoded_features = encoder.fit_transform(features)

# Save model artifacts
with open("model/encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

with open("model/data.pkl", "wb") as f:
    pickle.dump(df, f)

with open("model/features.pkl", "wb") as f:
    pickle.dump(encoded_features, f)

print("Model training completed.")
