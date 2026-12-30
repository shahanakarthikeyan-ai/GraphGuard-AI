
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

TRAIN = ROOT / "data/processed/splits/train.csv"
VALIDATION = ROOT / "data/processed/splits/validation.csv"

FEATURES = [
    "amount_to_orig_balance",
    "amount_to_dest_balance",
    "oldbalanceOrg",
    "amount",
]

for path in [TRAIN, VALIDATION]:

    print("\n" + "=" * 65)
    print(path.name)
    print("=" * 65)

    df = pd.read_csv(path, usecols=FEATURES + ["isFraud"])

    for feature in FEATURES:

        print(f"\nFEATURE: {feature}")

        print(
            df[feature].describe(
                percentiles=[
                    0.50,
                    0.90,
                    0.95,
                    0.99,
                    0.999,
                ]
            )
        )

        print(
            "Infinite values:",
            np.isinf(df[feature]).sum()
        )

        print(
            "Zero values:",
            (df[feature] == 0).sum()
        )

    print("\nFraud vs legitimate ratio means:")

    print(
        df.groupby("isFraud")[FEATURES]
        .mean()
        .T
    )

    del df
