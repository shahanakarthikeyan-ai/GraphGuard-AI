
from pathlib import Path
import gc
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ============================================================
# GRAPHGUARD AI - LIGHTGBM BASELINE V0.2
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/processed/splits/train.csv"
VALIDATION_PATH = ROOT / "data/processed/splits/validation.csv"
MODEL_DIR = ROOT / "ml/models"

MODEL_PATH = MODEL_DIR / "lightgbm_v0_2.txt"
METRICS_PATH = ROOT / "data/processed/lightgbm_v0_2_metrics.json"

TARGET = "isFraud"

FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "amount_to_orig_balance",
    "amount_to_dest_balance",
    "origin_balance_zero",
    "destination_balance_zero",
]

CATEGORICAL_FEATURES = ["type"]

# Keep thread count limited for the laptop.
NUM_THREADS = 4

# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data(path):
    print(f"\nLoading: {path.name}")

    df = pd.read_csv(path)

    required_columns = FEATURES + [TARGET]
    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Convert transaction type into categorical format.
    df["type"] = df["type"].astype("category")

    # Convert numerical columns safely.
    for col in FEATURES:
        if col not in CATEGORICAL_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)

    X = df[FEATURES].copy()
    y = df[TARGET].astype("int8").copy()

    del df
    gc.collect()

    print("Rows:", len(X))
    print("Fraud:", int(y.sum()))
    print("Legitimate:", int((y == 0).sum()))

    return X, y


# ============================================================
# 2. LOAD TRAINING AND VALIDATION DATA
# ============================================================

def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("GRAPHGUARD AI - LIGHTGBM V0.2")
    print("=" * 60)

    X_train, y_train = load_data(TRAIN_PATH)

    X_valid, y_valid = load_data(VALIDATION_PATH)

    # Ensure validation uses the same category definitions.
    categories = X_train["type"].cat.categories

    X_train["type"] = X_train["type"].cat.set_categories(categories)
    X_valid["type"] = X_valid["type"].cat.set_categories(categories)

    # ========================================================
    # 3. CLASS IMBALANCE
    # ========================================================

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    # Start with a moderate positive-class weight.
    # We will compare thresholds on validation data.
    scale_pos_weight = 100.0

    print("\nCLASS DISTRIBUTION")
    print("Legitimate:", negative_count)
    print("Fraud:", positive_count)
    print("Full imbalance ratio:", negative_count / positive_count)
    print("Initial scale_pos_weight:", scale_pos_weight)

    # ========================================================
    # 4. LIGHTGBM DATASETS
    # ========================================================

    train_dataset = lgb.Dataset(
        X_train,
        label=y_train,
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=True,
    )

    valid_dataset = lgb.Dataset(
        X_valid,
        label=y_valid,
        categorical_feature=CATEGORICAL_FEATURES,
        reference=train_dataset,
        free_raw_data=True,
    )

    # ========================================================
    # 5. MODEL PARAMETERS
    # ========================================================

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "boosting_type": "gbdt",

        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,

        "min_data_in_leaf": 100,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,

        "scale_pos_weight": scale_pos_weight,

        "max_bin": 127,
        "num_threads": NUM_THREADS,

        "verbosity": -1,
        "seed": 42,
        "feature_fraction_seed": 42,
        "bagging_seed": 42,

        "deterministic": True,
        "force_col_wise": True,
    }

    # ========================================================
    # 6. TRAIN MODEL
    # ========================================================

    print("\nStarting LightGBM training...")

    model = lgb.train(
        params=params,
        train_set=train_dataset,
        num_boost_round=500,
        valid_sets=[valid_dataset],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=25),
        ],
    )

    print("\nTraining completed.")
    print("Best iteration:", model.best_iteration)

    # ========================================================
    # 7. VALIDATION PREDICTIONS
    # ========================================================

    print("\nEvaluating validation data...")

    probabilities = model.predict(
        X_valid,
        num_iteration=model.best_iteration,
    )

    pr_auc = average_precision_score(y_valid, probabilities)

    print("\nVALIDATION PR-AUC:", round(pr_auc, 6))

    # ========================================================
    # 8. THRESHOLD EVALUATION
    # ========================================================

    thresholds = [
        0.01,
        0.05,
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
    ]

    results = []

    print("\nTHRESHOLD PERFORMANCE")
    print("-" * 85)

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_valid,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_valid,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_valid,
            predictions,
            zero_division=0,
        )

        tn, fp, fn, tp = confusion_matrix(
            y_valid,
            predictions,
            labels=[0, 1],
        ).ravel()

        fpr = fp / (fp + tn) if (fp + tn) else 0

        results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
        })

        print(
            f"{threshold:>8.2f} | "
            f"{precision:>9.4f} | "
            f"{recall:>8.4f} | "
            f"{f1:>8.4f} | "
            f"{fpr:>8.4f}"
        )

    # ========================================================
    # 9. BEST F1 THRESHOLD
    # ========================================================

    best_result = max(results, key=lambda item: item["f1"])

    print("\nBEST VALIDATION THRESHOLD")
    print("-" * 40)

    for key, value in best_result.items():
        print(f"{key}: {value}")

    # ========================================================
    # 10. FEATURE IMPORTANCE
    # ========================================================

    importance = pd.DataFrame({
        "feature": model.feature_name(),
        "importance_gain": model.feature_importance(
            importance_type="gain"
        ),
        "importance_split": model.feature_importance(
            importance_type="split"
        ),
    })

    importance = importance.sort_values(
        by="importance_gain",
        ascending=False,
    )

    print("\nFEATURE IMPORTANCE")
    print(importance.to_string(index=False))

    # ========================================================
    # 11. SAVE MODEL AND METRICS
    # ========================================================

    model.save_model(str(MODEL_PATH))

    metrics = {
        "model_version": "0.2",
        "model_name": "LightGBM",
        "best_iteration": model.best_iteration,
        "validation_pr_auc": float(pr_auc),
        "best_f1_result": best_result,
        "threshold_results": results,
        "feature_importance": importance.to_dict(
            orient="records"
        ),
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "scale_pos_weight": scale_pos_weight,
        "training_rows": len(X_train),
        "validation_rows": len(X_valid),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nMODEL SAVED:", MODEL_PATH)
    print("METRICS SAVED:", METRICS_PATH)

    print("\nGRAPHGUARD AI LIGHTGBM V0.2 COMPLETED.")

    del X_train, X_valid, y_train, y_valid
    del train_dataset, valid_dataset
    gc.collect()


if __name__ == "__main__":
    main()
