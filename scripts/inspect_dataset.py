
from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

CHUNK_SIZE = 200_000

def inspect_dataset():
    print("=" * 65)
    print("GRAPHGUARD AI - PAYSim DATASET INSPECTION")
    print("=" * 65)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    sample = pd.read_csv(DATA_PATH, nrows=5)

    print("\n1. COLUMN NAMES")
    print(sample.columns.tolist())

    print("\n2. SAMPLE RECORDS")
    print(sample.to_string(index=False))

    total_rows = 0
    fraud_count = 0
    flagged_count = 0
    missing_counts = None
    type_counts = {}
    amount_sum = 0.0
    amount_min = float("inf")
    amount_max = float("-inf")

    print("\n3. PROCESSING DATA IN CHUNKS...")

    for chunk in pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE):
        total_rows += len(chunk)

        fraud_count += int(chunk["isFraud"].sum())
        flagged_count += int(chunk["isFlaggedFraud"].sum())

        if missing_counts is None:
            missing_counts = chunk.isna().sum()
        else:
            missing_counts += chunk.isna().sum()

        for key, value in chunk["type"].value_counts().items():
            type_counts[key] = type_counts.get(key, 0) + int(value)

        amount_sum += chunk["amount"].sum()
        amount_min = min(amount_min, chunk["amount"].min())
        amount_max = max(amount_max, chunk["amount"].max())

        print(f"Processed {total_rows:,} transactions")

    legitimate_count = total_rows - fraud_count

    print("\n4. DATASET SUMMARY")
    print(f"Total transactions: {total_rows:,}")
    print(f"Fraud transactions: {fraud_count:,}")
    print(f"Legitimate transactions: {legitimate_count:,}")

    if total_rows:
        print(f"Fraud percentage: {fraud_count / total_rows * 100:.6f}%")
        print(f"Average amount: {amount_sum / total_rows:,.2f}")
        print(f"Minimum amount: {amount_min:,.2f}")
        print(f"Maximum amount: {amount_max:,.2f}")

    print("\n5. TRANSACTION TYPES")
    for key, value in sorted(type_counts.items()):
        print(f"{key}: {value:,}")

    print("\n6. FLAGGED FRAUD")
    print(f"Flagged transactions: {flagged_count:,}")

    print("\n7. MISSING VALUES")
    print(missing_counts.to_string())

    print("\n" + "=" * 65)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    inspect_dataset()
