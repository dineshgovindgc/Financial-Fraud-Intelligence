
"""Validate and preprocess PaySim in memory-efficient chunks."""

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "paysim.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = OUTPUT_DIR / "preprocessing_report.json"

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

NUMERIC_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

BALANCE_COLUMNS = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

VALID_TRANSACTION_TYPES = {
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
}


def clean_dataset():
    """Validate and save PaySim data in Parquet chunks."""

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find dataset: {RAW_PATH}\n"
            "Place the original CSV at data/raw/paysim.csv."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Validate the CSV header.
    header = pd.read_csv(RAW_PATH, nrows=0)
    header.columns = header.columns.str.strip()

    if list(header.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            "Unexpected dataset schema.\n"
            f"Expected: {EXPECTED_COLUMNS}\n"
            f"Found: {list(header.columns)}"
        )

    # Remove old generated Parquet chunks.
    # The original CSV is never deleted.
    for old_file in OUTPUT_DIR.glob("paysim_part_*.parquet"):
        old_file.unlink()

    stats = {
        "source_file": str(RAW_PATH.relative_to(PROJECT_ROOT)),
        "chunk_size": CHUNK_SIZE,
        "rows_processed": 0,
        "chunks_written": 0,
        "missing_values": {},
        "invalid_numeric_values": {},
        "invalid_transaction_types": {},
        "invalid_fraud_labels": 0,
        "invalid_flag_labels": 0,
        "negative_amount_rows": 0,
        "negative_balance_rows": 0,
        "zero_amount_rows": 0,
        "fraud_label_counts": {},
        "flag_label_counts": {},
        "transaction_type_counts": {},
    }

    reader = pd.read_csv(
        RAW_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        chunk.columns = chunk.columns.str.strip()
        stats["rows_processed"] += len(chunk)

        # Convert numeric columns while tracking invalid values.
        for column in NUMERIC_COLUMNS:
            original = chunk[column].copy()

            converted = pd.to_numeric(
                original,
                errors="coerce",
            )

            invalid_count = int(
                (original.notna() & converted.isna()).sum()
            )

            stats["invalid_numeric_values"][column] = (
                stats["invalid_numeric_values"].get(column, 0)
                + invalid_count
            )

            chunk[column] = converted

        # Account identifiers are categorical strings, not numbers.
        for column in ["nameOrig", "nameDest"]:
            chunk[column] = chunk[column].astype("string")

        chunk["type"] = (
            chunk["type"].astype("string").str.strip()
        )

        # Count missing values after numeric conversion.
        for column, count in chunk.isna().sum().items():
            stats["missing_values"][column] = (
                stats["missing_values"].get(column, 0)
                + int(count)
            )

        # Identify unexpected transaction types.
        invalid_types = (
            chunk["type"].notna()
            & ~chunk["type"].isin(VALID_TRANSACTION_TYPES)
        )

        for label, count in (
            chunk.loc[invalid_types, "type"]
            .value_counts()
            .items()
        ):
            key = str(label)

            stats["invalid_transaction_types"][key] = (
                stats["invalid_transaction_types"].get(key, 0)
                + int(count)
            )

        # Count fraud labels and existing rule-based flags.
        label_columns = [
            ("isFraud", "fraud_label_counts"),
            ("isFlaggedFraud", "flag_label_counts"),
        ]

        for column, counter_name in label_columns:
            invalid_label = (
                chunk[column].notna()
                & ~chunk[column].isin([0, 1])
            )

            if column == "isFraud":
                stats["invalid_fraud_labels"] += int(
                    invalid_label.sum()
                )
            else:
                stats["invalid_flag_labels"] += int(
                    invalid_label.sum()
                )

            counts = chunk[column].value_counts(dropna=False)

            for label, count in counts.items():
                key = (
                    "<MISSING>"
                    if pd.isna(label)
                    else str(label)
                )

                stats[counter_name][key] = (
                    stats[counter_name].get(key, 0)
                    + int(count)
                )

        # Record unusual amounts; do not delete those rows.
        stats["negative_amount_rows"] += int(
            (chunk["amount"] < 0).sum()
        )

        stats["zero_amount_rows"] += int(
            (chunk["amount"] == 0).sum()
        )

        # A negative balance is a review flag, not automatic proof
        # of invalid data.
        stats["negative_balance_rows"] += int(
            (chunk[BALANCE_COLUMNS] < 0)
            .any(axis=1)
            .sum()
        )

        # Aggregate transaction types across every chunk.
        type_counts = chunk["type"].value_counts(dropna=False)

        for label, count in type_counts.items():
            key = (
                "<MISSING>"
                if pd.isna(label)
                else str(label)
            )

            stats["transaction_type_counts"][key] = (
                stats["transaction_type_counts"].get(key, 0)
                + int(count)
            )

        # Save this chunk to Parquet.
        output_path = OUTPUT_DIR / (
            f"paysim_part_{chunk_number:03d}.parquet"
        )

        chunk.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        stats["chunks_written"] += 1

        print(
            f"\rProcessed {stats['rows_processed']:,} rows",
            end="",
            flush=True,
        )

    print("\n\nPreprocessing completed.")

    stats["source_file_size_mb"] = round(
        RAW_PATH.stat().st_size / (1024 ** 2),
        2,
    )

    # Calculate fraud rate using valid binary labels.
    fraud_count = stats["fraud_label_counts"].get("1", 0)
    valid_label_count = (
        stats["fraud_label_counts"].get("0", 0)
        + fraud_count
    )

    stats["valid_binary_fraud_labels"] = valid_label_count
    stats["fraud_rate_percent"] = (
        round(fraud_count / valid_label_count * 100, 6)
        if valid_label_count
        else None
    )

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2, default=str)

    print(f"Rows processed: {stats['rows_processed']:,}")
    print(f"Parquet files written: {stats['chunks_written']}")
    print(f"Fraud labels: {stats['fraud_label_counts']}")
    print(f"Flag labels: {stats['flag_label_counts']}")
    print(f"Fraud rate: {stats['fraud_rate_percent']}%")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    clean_dataset()
