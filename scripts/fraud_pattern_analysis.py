
from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

CHUNK_SIZE = 200_000

def analyze_patterns():
    print("=" * 65)
    print("GRAPHGUARD AI - FRAUD PATTERN ANALYSIS")
    print("=" * 65)

    fraud_by_type = {}
    total_by_type = {}
    fraud_by_step = {}
    fraud_amounts = []

    min_step = float("inf")
    max_step = float("-inf")

    for chunk in pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE):

        min_step = min(min_step, chunk["step"].min())
        max_step = max(max_step, chunk["step"].max())

        for transaction_type, group in chunk.groupby("type"):
            total_by_type[transaction_type] = (
                total_by_type.get(transaction_type, 0)
                + len(group)
            )

            fraud_by_type[transaction_type] = (
                fraud_by_type.get(transaction_type, 0)
                + int(group["isFraud"].sum())
            )

        fraud_rows = chunk[chunk["isFraud"] == 1]

        for step, count in fraud_rows["step"].value_counts().items():
            fraud_by_step[step] = (
                fraud_by_step.get(step, 0) + int(count)
            )

        fraud_amounts.extend(
            fraud_rows["amount"].tolist()
        )

    print("\n1. FRAUD BY TRANSACTION TYPE")

    for transaction_type in sorted(total_by_type):
        total = total_by_type[transaction_type]
        fraud = fraud_by_type[transaction_type]
        rate = fraud / total * 100

        print(
            f"{transaction_type:12} "
            f"Total={total:>10,} "
            f"Fraud={fraud:>6,} "
            f"Rate={rate:.4f}%"
        )

    print("\n2. FRAUD TIMELINE")
    print(f"Minimum step: {min_step}")
    print(f"Maximum step: {max_step}")
    print(f"Steps containing fraud: {len(fraud_by_step)}")

    print("\nTop 10 steps by fraud count:")

    for step, count in sorted(
        fraud_by_step.items(),
        key=lambda item: item[1],
        reverse=True
    )[:10]:
        print(f"Step {step}: {count:,} fraud transactions")

    print("\n3. FRAUD AMOUNT STATISTICS")

    fraud_series = pd.Series(fraud_amounts)

    print(fraud_series.describe().to_string())

    print("\n" + "=" * 65)
    print("FRAUD PATTERN ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    analyze_patterns()
