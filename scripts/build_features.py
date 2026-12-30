
from pathlib import Path
import pandas as pd

INPUT_PATH = Path(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

OUTPUT_PATH = Path(
    "data/processed/paysim_features.csv"
)

CHUNK_SIZE = 200_000

USE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud",
]

DTYPES = {
    "step": "int16",
    "type": "str",
    "amount": "float32",
    "oldbalanceOrg": "float32",
    "oldbalanceDest": "float32",
    "isFraud": "int8",
}


def build_features():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    fraud_rows = 0
    first_chunk = True

    print("=" * 60)
    print("GRAPHGUARD AI - FEATURE ENGINEERING")
    print("=" * 60)

    for chunk in pd.read_csv(
        INPUT_PATH,
        usecols=USE_COLUMNS,
        dtype=DTYPES,
        chunksize=CHUNK_SIZE,
    ):
        # Ratios using information available before the transaction
        chunk["amount_to_orig_balance"] = (
            chunk["amount"] / (chunk["oldbalanceOrg"] + 1.0)
        )

        chunk["amount_to_dest_balance"] = (
            chunk["amount"] / (chunk["oldbalanceDest"] + 1.0)
        )

        # Indicators for accounts with zero previous balance
        chunk["origin_balance_zero"] = (
            chunk["oldbalanceOrg"] == 0
        ).astype("int8")

        chunk["destination_balance_zero"] = (
            chunk["oldbalanceDest"] == 0
        ).astype("int8")

        fraud_rows += int(chunk["isFraud"].sum())
        total_rows += len(chunk)

        chunk.to_csv(
            OUTPUT_PATH,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
        )

        first_chunk = False

        print(f"Processed: {total_rows:,} rows")

    print("\nFEATURE ENGINEERING COMPLETED")
    print(f"Total rows: {total_rows:,}")
    print(f"Fraud rows: {fraud_rows:,}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Output size: {OUTPUT_PATH.stat().st_size:,} bytes")


if __name__ == "__main__":
    build_features()
