
import json
from pathlib import Path

import pandas as pd


# Project root: financial-fraud-intelligence/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "paysim.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_report.json"

CHUNK_SIZE = 250_000

EXPECTED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


def inspect_dataset():
    """Scan the complete dataset and write a JSON quality report."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download PaySim and place the CSV at data/raw/paysim.csv."
        )

    print(f"Dataset: {DATA_PATH}")
    print(f"File size: {DATA_PATH.stat().st_size / (1024**2):,.2f} MB")
    print(f"Reading in chunks of {CHUNK_SIZE:,} rows...\n")

    # Read a small sample to inspect column names and inferred types.
    sample = pd.read_csv(DATA_PATH, nrows=1_000)

    sample.columns = sample.columns.str.strip()

    actual_columns = list(sample.columns)

    report = {
        "file": DATA_PATH.name,
        "file_size_mb": round(
            DATA_PATH.stat().st_size / (1024**2), 2
        ),
        "expected_rows": 6_362_620,
        "expected_columns": EXPECTED_COLUMNS,
        "actual_columns": actual_columns,
        "missing_expected_columns": sorted(
            set(EXPECTED_COLUMNS) - set(actual_columns)
        ),
        "unexpected_columns": sorted(
            set(actual_columns) - set(EXPECTED_COLUMNS)
        ),
        "sample_dtypes": {
            column: str(dtype)
            for column, dtype in sample.dtypes.items()
        },
        "sample_rows": sample.head(5).to_dict(orient="records"),
    }

    if actual_columns != EXPECTED_COLUMNS:
        print("WARNING: Column names or column order differ.")
        print("Actual columns:", actual_columns)

    # Accumulators for the full-dataset scan.
    total_rows = 0
    missing_counts = {}
    fraud_counts = {}
    transaction_type_counts = {}
    invalid_label_counts = {}
    negative_amount_rows = 0
    negative_balance_rows = 0
    non_numeric_amount_rows = 0
    amount_min = None
    amount_max = None
    amount_sum = 0.0
    duplicate_rows_within_chunks = 0
    chunk_count = 0

    # Use pandas' chunked reader to limit memory usage.
    for chunk in pd.read_csv(
        DATA_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        chunk.columns = chunk.columns.str.strip()
        chunk_count += 1
        total_rows += len(chunk)

        # Count missing values.
        for column, count in chunk.isna().sum().items():
            missing_counts[column] = (
                missing_counts.get(column, 0) + int(count)
            )

        # Check for duplicate rows inside each individual chunk.
        # This does not detect duplicates across different chunks.
        duplicate_rows_within_chunks += int(
            chunk.duplicated().sum()
        )

        # Validate numeric fields used in financial analysis.
        numeric_columns = [
            "step",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "isFraud",
            "isFlaggedFraud",
        ]

        for column in numeric_columns:
            if column in chunk.columns:
                chunk[column] = pd.to_numeric(
                    chunk[column], errors="coerce"
                )

        # Count invalid numeric amounts.
        if "amount" in chunk.columns:
            non_numeric_amount_rows += int(
                chunk["amount"].isna().sum()
            )

            valid_amounts = chunk["amount"].dropna()

            if not valid_amounts.empty:
                current_min = float(valid_amounts.min())
                current_max = float(valid_amounts.max())

                amount_min = (
                    current_min if amount_min is None
                    else min(amount_min, current_min)
                )
                amount_max = (
                    current_max if amount_max is None
                    else max(amount_max, current_max)
                )
                amount_sum += float(valid_amounts.sum())

            negative_amount_rows += int(
                (chunk["amount"] < 0).sum()
            )

        # Negative balances are a data-quality flag to investigate,
        # not automatically proof of invalid data.
        balance_columns = [
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
        ]

        existing_balance_columns = [
            column for column in balance_columns
            if column in chunk.columns
        ]

        if existing_balance_columns:
            negative_balance_rows += int(
                (chunk[existing_balance_columns] < 0)
                .any(axis=1)
                .sum()
            )

        # Count transaction types.
        if "type" in chunk.columns:
            counts = chunk["type"].fillna(
                "<MISSING>"
            ).value_counts()

            for label, count in counts.items():
                transaction_type_counts[str(label)] = (
                    transaction_type_counts.get(str(label), 0)
                    + int(count)
                )

        # Count fraud labels.
        if "isFraud" in chunk.columns:
            counts = chunk["isFraud"].fillna(
                "<MISSING>"
            ).value_counts()

            for label, count in counts.items():
                fraud_counts[str(label)] = (
                    fraud_counts.get(str(label), 0)
                    + int(count)
                )

            invalid = chunk.loc[
                chunk["isFraud"].notna()
                & ~chunk["isFraud"].isin([0, 1]),
                "isFraud",
            ].value_counts()

            for label, count in invalid.items():
                invalid_label_counts[str(label)] = (
                    invalid_label_counts.get(str(label), 0)
                    + int(count)
                )

        print(
            f"\rProcessed {total_rows:,} rows "
            f"across {chunk_count} chunks",
            end="",
            flush=True,
        )

    print("\n\nInspection complete.")

    fraud_total = sum(
        count for label, count in fraud_counts.items()
        if label == "1" or label == "1.0"
    )

    report.update({
        "actual_rows": total_rows,
        "actual_column_count": len(actual_columns),
        "chunks_processed": chunk_count,
        "missing_values_by_column": missing_counts,
        "transaction_type_counts": transaction_type_counts,
        "fraud_label_counts": fraud_counts,
        "invalid_fraud_labels": invalid_label_counts,
        "fraud_row_count": fraud_total,
        "fraud_rate_percent": round(
            fraud_total / total_rows * 100, 6
        ) if total_rows else None,
        "amount_min": amount_min,
        "amount_max": amount_max,
        "amount_mean": round(
            amount_sum / total_rows, 4
        ) if total_rows and non_numeric_amount_rows == 0 else None,
        "negative_amount_rows": negative_amount_rows,
        "non_numeric_or_missing_amount_rows": (
            non_numeric_amount_rows
        ),
        "rows_with_any_negative_balance": negative_balance_rows,
        "duplicate_rows_within_chunks_only": (
            duplicate_rows_within_chunks
        ),
        "duplicate_check_limitation": (
            "Duplicates across separate chunks are not counted. "
            "A full-dataset duplicate check will be performed "
            "separately if needed."
        ),
    })

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=str)

    print(f"\nRows: {total_rows:,}")
    print(f"Columns: {len(actual_columns)}")
    print(f"Fraud-label counts: {fraud_counts}")
    print(f"Transaction types: {transaction_type_counts}")
    print(f"Fraud rate: {report['fraud_rate_percent']}%")
    print(f"\nQuality report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    inspect_dataset()
