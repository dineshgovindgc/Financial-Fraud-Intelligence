
from pathlib import Path
import json
import gc

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "features"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "model_evaluation"

RANDOM_STATE = 42
LEGITIMATE_SAMPLE_FRACTION = 0.05

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "origin_balance_error",
    "destination_balance_error",
    "amount_to_origin_balance",
    "origin_balance_zero_after",
    "destination_balance_unchanged",
    "log_amount",
]

CATEGORICAL_FEATURES = ["type"]
TARGET = "isFraud"


def load_training_sample():
    files = sorted(DATA_DIR.glob("paysim_part_*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No feature files found in {DATA_DIR}. "
            "Run the feature-engineering script first."
        )

    samples = []
    rng = np.random.default_rng(RANDOM_STATE)
    total_fraud = 0
    total_legitimate_sampled = 0

    for i, file in enumerate(files, start=1):
        df = pd.read_parquet(file)

        required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{file.name} is missing {sorted(missing)}")

        fraud = df[df[TARGET] == 1]
        legitimate = df[df[TARGET] == 0]

        # Retain every fraud record and sample legitimate records.
        n = max(1, int(len(legitimate) * LEGITIMATE_SAMPLE_FRACTION))
        n = min(n, len(legitimate))

        legitimate_sample = legitimate.sample(
            n=n,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )

        sample = pd.concat([fraud, legitimate_sample], ignore_index=True)
        samples.append(sample)

        total_fraud += len(fraud)
        total_legitimate_sampled += len(legitimate_sample)

        print(
            f"[{i}/{len(files)}] {file.name}: "
            f"{len(fraud):,} fraud, "
            f"{len(legitimate_sample):,} legitimate sampled"
        )

        del df, fraud, legitimate, legitimate_sample, sample
        gc.collect()

    data = pd.concat(samples, ignore_index=True)
    del samples
    gc.collect()

    data = data.sort_values("step").reset_index(drop=True)

    print(f"\nSample size: {len(data):,}")
    print(f"Fraud cases retained: {total_fraud:,}")
    print(f"Legitimate cases sampled: {total_legitimate_sampled:,}")
    print(f"Step range: {data['step'].min()} to {data['step'].max()}")

    return data


def make_pipeline(model):
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "model": name,
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_rows": int(len(y_test)),
        "test_fraud_cases": int(y_test.sum()),
    }

    print(f"\n{'=' * 55}")
    print(name)
    print(f"{'=' * 55}")
    print(classification_report(y_test, predictions, zero_division=0))
    print("PR-AUC:", round(results["pr_auc"], 5))
    print("ROC-AUC:", round(results["roc_auc"], 5))
    print("Confusion matrix:")
    print(np.array(results["confusion_matrix"]))

    return results


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_training_sample()

    # Use the earlier 80% of the timeline for training.
    # Keep the latest 20% completely separate for testing.
    split_step = data["step"].quantile(0.80)

    train = data[data["step"] <= split_step].copy()
    test = data[data["step"] > split_step].copy()

    if train.empty or test.empty:
        raise ValueError("Time-based train/test split produced an empty set.")

    X_train = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train[TARGET].astype(int)

    X_test = test[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_test = test[TARGET].astype(int)

    print(f"\nTraining rows: {len(train):,}")
    print(f"Testing rows: {len(test):,}")
    print(f"Training fraud cases: {int(y_train.sum()):,}")
    print(f"Testing fraud cases: {int(y_test.sum()):,}")
    print(f"Time split step: {split_step}")

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError(
            "The training or testing set contains only one target class. "
            "Check the step distribution before training."
        )

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=RANDOM_STATE,
        ),
    }

    results = []

    for name, estimator in models.items():
        print(f"\nTraining {name}...")
        pipeline = make_pipeline(estimator)
        pipeline.fit(X_train, y_train)

        result = evaluate_model(name, pipeline, X_test, y_test)
        results.append(result)

        joblib.dump(pipeline, MODEL_DIR / f"{name}.joblib")
        del pipeline
        gc.collect()

    summary = {
        "sampling": {
            "legitimate_sample_fraction_per_file": LEGITIMATE_SAMPLE_FRACTION,
            "fraud_sampling": "all fraud rows retained",
            "split_method": "chronological by step",
            "split_step": float(split_step),
        },
        "models": results,
        "best_model_by_pr_auc": max(results, key=lambda r: r["pr_auc"])["model"],
        "important_note": (
            "Metrics are measured on a sampled test set. "
            "Precision and PR-AUC reflect the sampled class distribution "
            "and should not be treated as production-population estimates."
        ),
    }

    with open(REPORT_DIR / "model_comparison.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining completed.")
    print(f"Models saved in: {MODEL_DIR}")
    print(f"Comparison report: {REPORT_DIR / 'model_comparison.json'}")
    print(f"Best model by PR-AUC: {summary['best_model_by_pr_auc']}")


if __name__ == "__main__":
    main()
