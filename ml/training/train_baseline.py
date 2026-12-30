
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TRAIN_PATH = Path("data/processed/splits/train.csv")
VALIDATION_PATH = Path("data/processed/splits/validation.csv")

MODEL_DIR = Path("ml/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "baseline_v0_1.joblib"

CHUNK_SIZE = 100_000

FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "amount_to_orig_balance",
    "amount_to_dest_balance",
    "origin_balance_zero",
    "destination_balance_zero",
]

TARGET = "isFraud"

# --------------------------------------------------
# DATA PREPROCESSING
# --------------------------------------------------

def prepare_features(chunk):
    X = chunk[FEATURES].copy()

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    return X.astype("float64")


# --------------------------------------------------
# BASELINE MODEL
# --------------------------------------------------

class IncrementalBaseline:

    def __init__(self):

        self.scaler = StandardScaler()

        self.model = SGDClassifier(
            loss="log_loss",
            class_weight=None,
            random_state=42,
            max_iter=1,
            tol=None,
            learning_rate="optimal",
        )

        self.fitted = False

    # ----------------------------------------------
    # PASS 1: FIT SCALER
    # ----------------------------------------------

    def fit_scaler(self):

        print("\nPHASE 1: FITTING SCALER")
        total_rows = 0

        for chunk in pd.read_csv(
            TRAIN_PATH,
            chunksize=CHUNK_SIZE
        ):

            X = prepare_features(chunk)

            self.scaler.partial_fit(X)

            total_rows += len(chunk)

            print(f"Scaler processed: {total_rows:,} rows")

        print("\nSCALER FIT COMPLETED")

    # ----------------------------------------------
    # PASS 2: CALCULATE CLASS WEIGHTS
    # ----------------------------------------------

    def calculate_class_weights(self):

        print("\nPHASE 2: CALCULATING CLASS WEIGHTS")

        counts = {0: 0, 1: 0}

        for chunk in pd.read_csv(
            TRAIN_PATH,
            usecols=[TARGET],
            chunksize=CHUNK_SIZE
        ):

            values = chunk[TARGET].value_counts()

            counts[0] += int(values.get(0, 0))
            counts[1] += int(values.get(1, 0))

        total = counts[0] + counts[1]

        if counts[0] == 0 or counts[1] == 0:
            raise ValueError("Training data must contain both classes.")

        class_weights = {
            0: total / (2 * counts[0]),
            1: total / (2 * counts[1]),
        }

        self.model.set_params(class_weight=class_weights)

        print("Legitimate transactions:", f"{counts[0]:,}")
        print("Fraud transactions:", f"{counts[1]:,}")
        print("Class weights:", class_weights)

    # ----------------------------------------------
    # PASS 3: TRAIN MODEL
    # ----------------------------------------------

    def train(self):

        print("\nPHASE 3: MODEL TRAINING")

        total_rows = 0

        for chunk in pd.read_csv(
            TRAIN_PATH,
            chunksize=CHUNK_SIZE
        ):

            X = prepare_features(chunk)
            y = chunk[TARGET].astype("int8")

            X_scaled = self.scaler.transform(X)

            if not self.fitted:

                self.model.partial_fit(
                    X_scaled,
                    y,
                    classes=np.array([0, 1])
                )

                self.fitted = True

            else:

                self.model.partial_fit(
                    X_scaled,
                    y
                )

            total_rows += len(chunk)

            print(f"Training processed: {total_rows:,} rows")

        print("\nTRAINING COMPLETED")

    # ----------------------------------------------
    # VALIDATION
    # ----------------------------------------------

    def evaluate(self):

        print("\nPHASE 4: VALIDATION")

        y_true_parts = []
        probability_parts = []

        for chunk in pd.read_csv(
            VALIDATION_PATH,
            chunksize=CHUNK_SIZE
        ):

            X = prepare_features(chunk)

            y_true_parts.append(
                chunk[TARGET].to_numpy()
            )

            X_scaled = self.scaler.transform(X)

            probabilities = self.model.predict_proba(
                X_scaled
            )[:, 1]

            probability_parts.append(probabilities)

        y_true = np.concatenate(y_true_parts)
        probabilities = np.concatenate(probability_parts)

        pr_auc = average_precision_score(
            y_true,
            probabilities
        )

        print("\nVALIDATION PR-AUC:", round(pr_auc, 6))

        # ------------------------------------------
        # THRESHOLD COMPARISON
        # ------------------------------------------

        print("\nTHRESHOLD COMPARISON")

        for threshold in [0.3, 0.5, 0.7]:

            predictions = (
                probabilities >= threshold
            ).astype("int8")

            precision = precision_score(
                y_true,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_true,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_true,
                predictions,
                zero_division=0
            )

            matrix = confusion_matrix(
                y_true,
                predictions,
                labels=[0, 1]
            )

            tn, fp, fn, tp = matrix.ravel()

            false_positive_rate = (
                fp / (fp + tn) if (fp + tn) else 0
            )

            print("\n------------------------------")
            print("Threshold:", threshold)
            print("Precision:", round(precision, 6))
            print("Recall:", round(recall, 6))
            print("F1-score:", round(f1, 6))
            print(
                "False positive rate:",
                round(false_positive_rate, 6)
            )

            print("Confusion Matrix:")
            print(matrix)

        print("\nCLASSIFICATION REPORT (0.5 THRESHOLD)")

        predictions = (
            probabilities >= 0.5
        ).astype("int8")

        print(
            classification_report(
                y_true,
                predictions,
                zero_division=0
            )
        )

    # ----------------------------------------------
    # SAVE MODEL
    # ----------------------------------------------

    def save_model(self):

        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "features": FEATURES,
                "model_version": "0.1.0",
                "training_dataset": "PaySim",
            },
            MODEL_PATH
        )

        print("\nMODEL SAVED SUCCESSFULLY")
        print("Location:", MODEL_PATH)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("GRAPHGUARD AI - BASELINE FRAUD DETECTION")
    print("=" * 55)

    pipeline = IncrementalBaseline()

    pipeline.fit_scaler()

    pipeline.calculate_class_weights()

    pipeline.train()

    pipeline.evaluate()

    pipeline.save_model()

    print("\nGRAPHGUARD AI BASELINE PIPELINE COMPLETED")
