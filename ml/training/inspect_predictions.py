
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

bundle = joblib.load("ml/models/baseline_v0_1.joblib")

model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

validation_path = Path("data/processed/splits/validation.csv")

scores = []
labels = []

for chunk in pd.read_csv(validation_path, chunksize=100_000):
    X = chunk[features].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0).astype("float64")

    probabilities = model.predict_proba(
        scaler.transform(X)
    )[:, 1]

    scores.append(probabilities)
    labels.append(chunk["isFraud"].to_numpy())

scores = np.concatenate(scores)
labels = np.concatenate(labels)

print("\nPREDICTION DISTRIBUTION")
print(pd.Series(scores).describe(
    percentiles=[0.50, 0.90, 0.95, 0.99, 0.999]
))

print("\nPROBABILITY CHECKS")
print("Finite:", np.isfinite(scores).all())
print("Minimum:", scores.min())
print("Maximum:", scores.max())
print("Unique scores:", len(np.unique(scores)))
print("Scores >= 0.99:", int((scores >= 0.99).sum()))
print("Scores >= 0.999:", int((scores >= 0.999).sum()))
print("Fraud average score:", scores[labels == 1].mean())
print("Legitimate average score:", scores[labels == 0].mean())
