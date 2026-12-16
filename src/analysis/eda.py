
from pathlib import Path
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import PROJECT_ROOT

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD PROCESSED DATA
# --------------------------------------------------

def load_processed_data():
    files = sorted(PROCESSED_DIR.glob("paysim_part_*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {PROCESSED_DIR}. "
            "Run the preprocessing script first."
        )

    print(f"Loading {len(files)} Parquet files...")

    data = pd.concat(
        [pd.read_parquet(file) for file in files],
        ignore_index=True
    )

    print(f"Loaded {len(data):,} rows and {len(data.columns)} columns.")
    return data


# --------------------------------------------------
# GENERATE SUMMARY STATISTICS
# --------------------------------------------------

def generate_summary(data):
    fraud_count = int((data["isFraud"] == 1).sum())
    legitimate_count = int((data["isFraud"] == 0).sum())
    total = len(data)

    summary = {
        "total_transactions": total,
        "fraud_transactions": fraud_count,
        "legitimate_transactions": legitimate_count,
        "fraud_rate_percent": round(
            fraud_count / total * 100, 6
        ) if total else 0,
        "total_transaction_amount": float(data["amount"].sum()),
        "average_transaction_amount": float(data["amount"].mean()),
        "median_transaction_amount": float(data["amount"].median()),
        "fraud_amount": float(
            data.loc[data["isFraud"] == 1, "amount"].sum()
        ),
        "fraud_by_type": {
            str(key): int(value)
            for key, value in data.loc[
                data["isFraud"] == 1, "type"
            ].value_counts().items()
        },
    }

    with open(REPORTS_DIR / "eda_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\n--- DATA SUMMARY ---")
    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


# --------------------------------------------------
# CHART 1: FRAUD VS LEGITIMATE
# --------------------------------------------------

def plot_fraud_distribution(data):
    counts = data["isFraud"].value_counts().reindex(
        [0, 1], fill_value=0
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(
        x=["Legitimate", "Fraud"],
        y=counts.values
    )
    plt.title("Fraud vs Legitimate Transactions")
    plt.ylabel("Number of Transactions")
    plt.xlabel("Transaction Class")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "fraud_distribution.png",
        dpi=300
    )
    plt.close()


# --------------------------------------------------
# CHART 2: TRANSACTION TYPES
# --------------------------------------------------

def plot_transaction_types(data):
    fraud_by_type = (
        data[data["isFraud"] == 1]["type"]
        .value_counts()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(
        x=fraud_by_type.index,
        y=fraud_by_type.values
    )
    plt.title("Fraud Transactions by Transaction Type")
    plt.xlabel("Transaction Type")
    plt.ylabel("Number of Fraud Transactions")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "fraud_by_transaction_type.png",
        dpi=300
    )
    plt.close()


# --------------------------------------------------
# CHART 3: TRANSACTION AMOUNT DISTRIBUTION
# --------------------------------------------------

def plot_amount_distribution(data):
    # Log scale makes the highly skewed amounts easier to inspect.
    fraud_data = data.loc[
        (data["isFraud"] == 1) & (data["amount"] > 0),
        "amount"
    ]

    legitimate_data = data.loc[
        (data["isFraud"] == 0) & (data["amount"] > 0),
        "amount"
    ]

    plt.figure(figsize=(10, 6))

    sns.histplot(
        np.log10(legitimate_data),
        bins=60,
        stat="density",
        color="steelblue",
        alpha=0.45,
        label="Legitimate"
    )

    sns.histplot(
        np.log10(fraud_data),
        bins=60,
        stat="density",
        color="darkred",
        alpha=0.55,
        label="Fraud"
    )

    plt.title("Transaction Amount Distribution (Log10 Scale)")
    plt.xlabel("Log10(Transaction Amount)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "amount_distribution.png",
        dpi=300
    )
    plt.close()


# --------------------------------------------------
# CHART 4: FRAUD OVER TIME
# --------------------------------------------------

def plot_fraud_over_time(data):
    fraud_by_step = (
        data.groupby("step")["isFraud"]
        .agg(["sum", "count"])
        .reset_index()
    )

    fraud_by_step["fraud_rate_percent"] = (
        fraud_by_step["sum"] /
        fraud_by_step["count"] * 100
    )

    plt.figure(figsize=(12, 5))
    plt.plot(
        fraud_by_step["step"],
        fraud_by_step["fraud_rate_percent"]
    )

    plt.title("Fraud Rate Across Simulation Steps")
    plt.xlabel("Simulation Step")
    plt.ylabel("Fraud Rate (%)")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "fraud_over_time.png",
        dpi=300
    )
    plt.close()


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    sns.set_theme(style="whitegrid")

    data = load_processed_data()

    # Convert numeric columns to numeric safely.
    for column in [
        "step", "amount", "oldbalanceOrg",
        "newbalanceOrig", "oldbalanceDest",
        "newbalanceDest", "isFraud", "isFlaggedFraud"
    ]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    # Keep only rows with valid fraud labels for the analysis.
    data = data[data["isFraud"].isin([0, 1])].copy()

    if data.empty:
        raise ValueError(
            "No valid fraud labels found. Check the processed data."
        )

    generate_summary(data)
    plot_fraud_distribution(data)
    plot_transaction_types(data)
    plot_amount_distribution(data)
    plot_fraud_over_time(data)

    print("\nEDA completed successfully.")
    print(f"Summary report: {REPORTS_DIR / 'eda_summary.json'}")
    print(f"Charts saved in: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
