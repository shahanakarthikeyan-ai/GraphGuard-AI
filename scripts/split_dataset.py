
from pathlib import Path
import pandas as pd

INPUT_PATH = Path("data/processed/paysim_features.csv")
OUTPUT_DIR = Path("data/processed/splits")

CHUNK_SIZE = 200_000

# Chronological split based on the observed step range: 1–743
TRAIN_END = 520
VALIDATION_END = 631

SPLITS = {
    "train": (1, TRAIN_END),
    "validation": (TRAIN_END + 1, VALIDATION_END),
    "test": (VALIDATION_END + 1, 743),
}


def split_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name in SPLITS:
        output_file = OUTPUT_DIR / f"{name}.csv"
        if output_file.exists():
            output_file.unlink()

    counts = {
        name: {"rows": 0, "fraud": 0}
        for name in SPLITS
    }

    print("GRAPHGUARD AI - CHRONOLOGICAL DATA SPLIT")
    print("-" * 55)

    for chunk in pd.read_csv(
        INPUT_PATH,
        chunksize=CHUNK_SIZE
    ):
        for name, (start, end) in SPLITS.items():
            subset = chunk[
                chunk["step"].between(start, end)
            ]

            if subset.empty:
                continue

            output_file = OUTPUT_DIR / f"{name}.csv"

            subset.to_csv(
                output_file,
                mode="a",
                header=not output_file.exists(),
                index=False
            )

            counts[name]["rows"] += len(subset)
            counts[name]["fraud"] += int(
                subset["isFraud"].sum()
            )

        print("Processed another chunk...")

    print("\nSPLIT SUMMARY")
    print("-" * 55)

    for name, values in counts.items():
        rows = values["rows"]
        fraud = values["fraud"]
        percentage = fraud / rows * 100 if rows else 0

        print(f"\n{name.upper()}")
        print(f"Transactions: {rows:,}")
        print(f"Fraud: {fraud:,}")
        print(f"Fraud rate: {percentage:.6f}%")

    total = sum(v["rows"] for v in counts.values())
    total_fraud = sum(v["fraud"] for v in counts.values())

    print("\nTOTAL ROWS:", f"{total:,}")
    print("TOTAL FRAUD:", f"{total_fraud:,}")
    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    split_dataset()
