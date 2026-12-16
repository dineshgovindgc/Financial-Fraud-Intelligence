
from pathlib import Path
import json

import pandas as pd
import joblib
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "reports" / "model_evaluation" / "model_comparison.json"
MODEL_DIR = ROOT / "models"

# Load existing training report
with open(REPORT_PATH, "r") as f:
    report = json.load(f)

print("\n=== Existing Model Comparison ===")

for item in report.get("models", []):
    print(f"\nModel: {item.get('model', item.get('name', 'Unknown'))}")
    for metric in [
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "test_rows",
        "test_fraud_cases",
    ]:
        if metric in item:
            print(f"{metric}: {item[metric]}")

print("\nBest model by PR-AUC:",
      report.get("best_model_by_pr_auc", "Not recorded"))

print("\nImportant:", report.get("important_note", ""))
print(
    "\nNote: This script displays saved metrics only. "
    "It does not retrain models or recalculate test predictions."
)
