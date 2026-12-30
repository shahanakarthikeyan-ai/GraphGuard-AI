
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
)

MODEL_PATH = Path("ml/models/baseline_v0_1.joblib")
VALIDATION_PATH = Path("data/processed/splits/validation.csv")

CHUNK_SIZE = 100_000

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

y_parts = []
score_parts = []

print("GRAPHGUARD AI - THRESHOLD ANALYSIS")
print("-" * 50)

for chunk in pd.read_csv(
    VALIDATION_PATH,
    chunksize=CHUNK_SIZE
):
    X = chunk[features].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0).astype("float64")

    scores = model.predict_proba(
        scaler.transform(X)
    )[:, 1]

    y_parts.append(chunk["isFraud"].to_numpy())
    score_parts.append(scores)

y_true = np.concatenate(y_parts)
scores = np.concatenate(score_parts)

print("\nValidation transactions:", len(y_true))
print("Fraud transactions:", int(y_true.sum()))

print(
    "PR-AUC:",
    round(average_precision_score(y_true, scores), 6)
)

precision, recall, thresholds = precision_recall_curve(
    y_true,
    scores
)

# Maximum F1 threshold
f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

best_index = int(np.argmax(f1_scores))
best_threshold = thresholds[best_index]

print("\nBEST F1 THRESHOLD")
print("Threshold:", best_threshold)
print("Precision:", precision[best_index])
print("Recall:", recall[best_index])
print("F1:", f1_scores[best_index])

# Highest recall available at selected precision targets
print("\nPRECISION TARGET ANALYSIS")

for target in [0.05, 0.10, 0.20, 0.30, 0.50]:

    valid_indices = np.where(
        precision[:-1] >= target
    )[0]

    if len(valid_indices) == 0:
        print(f"Precision >= {target:.0%}: Not achieved")
        continue

    index = valid_indices[
        np.argmax(recall[valid_indices])
    ]

    print(
        f"Precision >= {target:.0%} | "
        f"Threshold: {thresholds[index]:.6f} | "
        f"Actual precision: {precision[index]:.4f} | "
        f"Recall: {recall[index]:.4f}"
    )

# Save precision-recall curve data
results = pd.DataFrame({
    "threshold": thresholds,
    "precision": precision[:-1],
    "recall": recall[:-1],
    "f1": f1_scores,
})

output_path = Path("data/processed/threshold_analysis.csv")
results.to_csv(output_path, index=False)

print("\nThreshold analysis saved:", output_path)

# Best F1 confusion matrix
predictions = (scores >= best_threshold).astype("int8")

tn, fp, fn, tp = confusion_matrix(
    y_true,
    predictions,
    labels=[0, 1]
).ravel()

print("\nBEST F1 CONFUSION MATRIX")
print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)
