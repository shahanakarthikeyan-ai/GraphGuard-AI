from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "TRAIN": ROOT / "data/processed/splits/train.csv",
    "VALIDATION": ROOT / "data/processed/splits/validation.csv",
}

FEATURES = [
    "amount_to_orig_balance",
    "amount_to_dest_balance",
    "oldbalanceOrg",
    "amount",
]

for name, path in FILES.items():

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    df = pd.read_csv(path, usecols=FEATURES + ["isFraud"])

    for label, group in df.groupby("isFraud"):

        class_name = "FRAUD" if label == 1 else "LEGITIMATE"

        print(f"\n--- {class_name} ({len(group):,} transactions) ---")

        print(
            group[FEATURES]
            .describe(percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.999])
            .round(3)
        )

    del df