
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "statistical_tests"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
BALANCE_TOLERANCE = 0.01

COLUMNS = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "isFraud",
]


# ==================================================
# LOAD REQUIRED DATA
# ==================================================

def load_data():
    files = sorted(PROCESSED_DIR.glob("paysim_part_*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {PROCESSED_DIR}"
        )

    print(f"Reading {len(files)} processed files...")

    frames = []

    for file in files:
        df = pd.read_parquet(file, columns=COLUMNS)

        for col in [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "isFraud",
        ]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df[df["isFraud"].isin([0, 1])].copy()
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    print(f"Loaded {len(data):,} valid-label transactions.")
    return data


# ==================================================
# TEST 1: FRAUD RATE BY TRANSACTION TYPE
# ==================================================

def test_fraud_by_type(data):
    table = pd.crosstab(data["type"], data["isFraud"])
    table = table.reindex(columns=[0, 1], fill_value=0)

    # Chi-square test of independence
    chi2, p_value, dof, expected = chi2_contingency(table)

    rates = (
        data.groupby("type", observed=True)["isFraud"]
        .agg(transactions="count", fraud_transactions="sum")
        .reset_index()
    )

    rates["fraud_rate_percent"] = (
        rates["fraud_transactions"]
        / rates["transactions"]
        * 100
    )

    rates = rates.sort_values(
        "fraud_rate_percent", ascending=False
    )

    rates.to_csv(
        OUTPUT_DIR / "fraud_rate_by_type.csv",
        index=False
    )

    result = {
        "test": "Chi-square test of independence",
        "null_hypothesis": (
            "Fraud status is independent of transaction type."
        ),
        "chi_square_statistic": float(chi2),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_value),
        "significant_at_0_05": bool(p_value < 0.05),
        "transaction_type_rates": rates.to_dict(orient="records"),
    }

    return result, table


# ==================================================
# TEST 2: TRANSACTION AMOUNTS
# ==================================================

def test_transaction_amount(data):
    amounts = data[["amount", "isFraud"]].dropna()
    amounts = amounts[amounts["amount"] >= 0]

    fraud = amounts.loc[
        amounts["isFraud"] == 1, "amount"
    ]

    legitimate = amounts.loc[
        amounts["isFraud"] == 0, "amount"
    ]

    # Use a reproducible sample of legitimate transactions to
    # reduce memory and computation requirements.
    sample_size = min(100_000, len(legitimate))

    legitimate_sample = legitimate.sample(
        n=sample_size,
        random_state=RANDOM_SEED
    )

    # Rank-based test; no normality assumption is required.
    statistic, p_value = mannwhitneyu(
        fraud,
        legitimate_sample,
        alternative="two-sided"
    )

    result = {
        "test": "Mann-Whitney U test",
        "null_hypothesis": (
            "Fraud and legitimate transaction amounts have "
            "the same distribution."
        ),
        "fraud_sample_size": int(len(fraud)),
        "legitimate_sample_size": int(len(legitimate_sample)),
        "fraud_median_amount": float(fraud.median()),
        "legitimate_sample_median_amount": float(
            legitimate_sample.median()
        ),
        "u_statistic": float(statistic),
        "p_value": float(p_value),
        "significant_at_0_05": bool(p_value < 0.05),
        "note": (
            "All valid fraud amounts are used; legitimate amounts "
            "are sampled reproducibly. Statistical significance "
            "does not establish causation."
        ),
    }

    return result


# ==================================================
# TEST 3: ORIGIN BALANCE MISMATCH
# ==================================================

def test_balance_mismatch(data):
    eligible = data[
        data["type"].isin(["TRANSFER", "CASH_OUT"])
        & data["amount"].notna()
        & data["oldbalanceOrg"].notna()
        & data["newbalanceOrig"].notna()
    ].copy()

    eligible["balance_error"] = (
        eligible["oldbalanceOrg"]
        - eligible["amount"]
        - eligible["newbalanceOrig"]
    )

    eligible["balance_mismatch"] = (
        eligible["balance_error"].abs()
        > BALANCE_TOLERANCE
    )

    table = pd.crosstab(
        eligible["isFraud"],
        eligible["balance_mismatch"]
    )

    table = table.reindex(
        index=[0, 1],
        columns=[False, True],
        fill_value=0
    )

    chi2, p_value, dof, expected = chi2_contingency(table)

    rates = (
        eligible.groupby("isFraud", observed=True)
        .agg(
            transactions=("balance_mismatch", "size"),
            mismatches=("balance_mismatch", "sum"),
        )
        .reset_index()
    )

    rates["class_label"] = rates["isFraud"].map({
        0: "Legitimate",
        1: "Fraud",
    })

    rates["mismatch_rate_percent"] = (
        rates["mismatches"] / rates["transactions"] * 100
    )

    rates.to_csv(
        OUTPUT_DIR / "balance_mismatch_rates.csv",
        index=False
    )

    result = {
        "test": "Chi-square test of independence",
        "null_hypothesis": (
            "Fraud status and origin balance mismatch are independent "
            "within TRANSFER and CASH_OUT transactions."
        ),
        "transaction_types": ["TRANSFER", "CASH_OUT"],
        "balance_tolerance": BALANCE_TOLERANCE,
        "chi_square_statistic": float(chi2),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_value),
        "significant_at_0_05": bool(p_value < 0.05),
        "mismatch_rates": rates.to_dict(orient="records"),
        "caution": (
            "A mismatch is an analytical signal, not proof of fraud. "
            "PaySim contains balance inconsistencies by design."
        ),
    }

    return result


# ==================================================
# MAIN
# ==================================================

def main():
    data = load_data()

    print("\nRunning test 1: Fraud by transaction type...")
    type_result, type_table = test_fraud_by_type(data)

    print("\nRunning test 2: Transaction amount distributions...")
    amount_result = test_transaction_amount(data)

    print("\nRunning test 3: Origin balance mismatches...")
    balance_result = test_balance_mismatch(data)

    results = {
        "fraud_by_transaction_type": type_result,
        "transaction_amounts": amount_result,
        "origin_balance_mismatch": balance_result,
        "significance_level": 0.05,
        "interpretation_note": (
            "A p-value below 0.05 provides evidence against the "
            "corresponding null hypothesis. It does not establish "
            "causation or practical importance."
        ),
    }

    output_path = OUTPUT_DIR / "statistical_test_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    print("\n" + "=" * 55)
    print("STATISTICAL TEST RESULTS")
    print("=" * 55)

    for name, result in [
        ("Fraud by transaction type", type_result),
        ("Transaction amounts", amount_result),
        ("Origin balance mismatch", balance_result),
    ]:
        print(f"\n{name}")
        print(f"p-value: {result['p_value']:.6g}")
        print(
            "Significant at 0.05:",
            result["significant_at_0_05"]
        )

    print(f"\nResults saved to: {output_path}")
    print("Statistical testing completed successfully.")


if __name__ == "__main__":
    main()
