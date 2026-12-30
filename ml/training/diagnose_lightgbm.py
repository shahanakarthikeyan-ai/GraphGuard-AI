
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "ml/models/lightgbm_v0_2.txt"
VALIDATION_PATH = ROOT / "data/processed/splits/validation.csv"

print("Loading model...")
model = lgb.Booster(model_file=str(MODEL_PATH))

print("Loading validation data...")
df = pd.read_csv(VALIDATION_PATH)

features = model.feature_name()

df["type"] = df["type"].astype("category")

X = df[features].copy()
y = df["isFraud"].astype(int)

# Match categorical feature levels used during training.
X["type"] = X["type"].cat.set_categories(
    model.pandas_categorical[0]
)

print("\nModel information")
print("Number of trees:", model.num_trees())
print("Best iteration:", model.best_iteration)
print("Features:", features)

print("\nGenerating predictions...")
probabilities = model.predict(X)

print("\nPROBABILITY DISTRIBUTION")
print(pd.Series(probabilities).describe(
    percentiles=[
        0.01, 0.05, 0.10, 0.25,
        0.50, 0.75, 0.90, 0.95, 0.99
    ]
))

print("\nPREDICTION CHECKS")
print("Minimum:", probabilities.min())
print("Maximum:", probabilities.max())
print("Unique scores:", len(np.unique(probabilities)))
print("Scores >= 0.01:", (probabilities >= 0.01).sum())
print("Scores >= 0.50:", (probabilities >= 0.50).sum())
print("Scores >= 0.90:", (probabilities >= 0.90).sum())

print("\nAVERAGE PRECISION")
print("Scikit-learn AP:", average_precision_score(y, probabilities))

print("\nFRAUD VS LEGITIMATE SCORES")
print("Fraud mean:", probabilities[y == 1].mean())
print("Legitimate mean:", probabilities[y == 0].mean())

print("\nFIRST 20 SCORES")
print(probabilities[:20])
