
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "features"

INPUT_FILES = sorted(INPUT_DIR.glob("paysim_part_*.parquet"))

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create transaction-risk features without using customer IDs."""

    df = df[REQUIRED_COLUMNS].copy()

    # How far the origin balance is from the expected balance.
    df["origin_balance_error"] = (
        df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    )

    # How far the destination balance is from the expected balance.
    df["destination_balance_error"] = (
        df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    )

    # Scale transaction amount relative to the origin's starting balance.
    df["amount_to_origin_balance"] = (
        df["amount"] / df["oldbalanceOrg"].clip(lower=1)
    )

    # Transaction and balance behaviour indicators.
    df["origin_balance_zero_after"] = (
        df["newbalanceOrig"] == 0
    ).astype("int8")

    df["destination_balance_unchanged"] = (
        df["oldbalanceDest"] == df["newbalanceDest"]
    ).astype("int8")

    # Reduce skew in transaction amounts.
    df["log_amount"] = np.log1p(df["amount"].clip(lower=0))

    return df


def main():
    if not INPUT_FILES:
        raise FileNotFoundError(
            f"No paysim_part_*.parquet files found in {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(INPUT_FILES)} input files.")
    print(f"Output directory: {OUTPUT_DIR}")

    total_rows = 0

    for index, input_file in enumerate(INPUT_FILES, start=1):
        output_file = OUTPUT_DIR / input_file.name

        df = pd.read_parquet(input_file)

        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(
                f"{input_file.name} is missing columns: {sorted(missing)}"
            )

        features = engineer_features(df)

        # Compressed Parquet helps conserve disk space.
        features.to_parquet(
            output_file,
            index=False,
            compression="zstd",
        )

        total_rows += len(features)

        print(
            f"[{index}/{len(INPUT_FILES)}] "
            f"{input_file.name}: {len(features):,} rows processed"
        )

        del df, features

    print("\nFeature engineering completed.")
    print(f"Total rows processed: {total_rows:,}")
    print(f"Files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
