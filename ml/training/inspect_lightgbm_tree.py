
from pathlib import Path
import json

import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "ml/models/lightgbm_v0_2.txt"

model = lgb.Booster(model_file=str(MODEL_PATH))

tree_data = model.dump_model()

print("=" * 60)
print("GRAPHGUARD AI - LIGHTGBM TREE INSPECTION")
print("=" * 60)

print("\nNumber of trees:", len(tree_data["tree_info"]))
print("Feature names:", tree_data["feature_names"])

for tree in tree_data["tree_info"]:
    print("\nTree index:", tree["tree_index"])
    print("Tree structure:")

    print(json.dumps(
        tree["tree_structure"],
        indent=4
    ))

print("\nFEATURE IMPORTANCE")
for name, gain, split in zip(
    model.feature_name(),
    model.feature_importance(importance_type="gain"),
    model.feature_importance(importance_type="split"),
):
    print(
        f"{name:30s} "
        f"gain={gain:.4f} "
        f"split={split}"
    )
