# Financial Fraud Intelligence & Transaction Risk Analytics

An end-to-end data analytics and machine learning project for identifying fraudulent financial transactions, uncovering suspicious transaction patterns, and analyzing transaction risk using large-scale financial data.

## Overview

Financial fraud detection is a highly imbalanced classification problem in which fraudulent transactions represent only a small fraction of total activity. This project analyzes the PaySim synthetic financial transaction dataset to identify fraud patterns, engineer meaningful transaction features, compare machine learning models, and present insights through an interactive Streamlit dashboard.

The project combines exploratory data analysis (EDA), statistical hypothesis testing, feature engineering, machine learning, and interactive visualization in a single Python-based workflow.

## Key Features

- **Large-scale transaction analysis:** Process approximately 6.36 million financial transactions.
- **Exploratory data analysis:** Examine fraud distribution, transaction amounts, transaction types, and temporal patterns.
- **Fraud risk analysis:** Compare fraud patterns across transaction categories and investigate suspicious balance changes.
- **Statistical testing:** Analyze differences in fraud rates and balance mismatch patterns.
- **Feature engineering:** Create transaction-level indicators to capture unusual financial behavior.
- **Machine learning:** Train and compare Logistic Regression and Random Forest classifiers.
- **Interactive dashboard:** Explore transaction patterns, filter data, review model comparisons, and inspect transactions.
- **Transaction risk prediction:** Submit transaction details to obtain a model-generated fraud score.
- **Reproducible workflow:** Organize data processing, modeling, reporting, and visualization into separate modules.

## Dataset

**Dataset:** PaySim — Synthetic Financial Dataset for Fraud Detection

The dataset simulates financial transactions and contains transaction details, sender and receiver balance information, and fraud labels.

### Dataset characteristics

| Attribute | Description |
|---|---|
| Approximate transactions | 6.36 million |
| Fraudulent transactions | 8,213 |
| Fraud prevalence | Approximately 0.129% |
| Transaction types | CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER |
| Target variable | `isFraud` |
| Fraud indicator | `isFlaggedFraud` |

The dataset is highly imbalanced: legitimate transactions substantially outnumber fraudulent transactions. This makes precision, recall, F1-score, and Precision-Recall AUC particularly relevant evaluation metrics.

**Data availability:** The raw dataset is not included in this repository because of its size. Obtain the PaySim dataset from its original source and place it in the expected data directory before running the complete pipeline.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Statistical analysis | SciPy, where used by the analysis scripts |
| Machine learning | Scikit-learn |
| Model persistence | Joblib |
| Interactive dashboard | Streamlit |
| Data storage | CSV and Parquet |
| Development environment | VS Code, virtual environment |

## Project Architecture

```text
Financial-Fraud-Intelligence/
│
├── data/
│   ├── raw/                   # Original dataset (not committed)
│   ├── processed/             # Processed Parquet files
│   └── features/              # Engineered transaction features
│
├── src/
│   ├── config.py              # Project configuration and paths
│   ├── features/
│   │   └── build_features.py  # Feature engineering
│   ├── models/
│   │   ├── train_model.py     # Model training and comparison
│   │   └── evaluate_model.py  # Display saved evaluation metrics
│   └── dashboard/
│       └── app.py             # Streamlit dashboard and prediction UI
│
├── models/                    # Saved trained models
│
├── reports/
│   ├── figures/               # EDA visualizations
│   ├── risk_analysis/         # Fraud risk summaries
│   ├── statistical_tests/     # Statistical analysis outputs
│   └── model_evaluation/      # Model comparison results
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure above summarizes the current workflow. Include only files and directories that exist in your repository.*

## Data Analysis and Feature Engineering

The project investigates transaction behavior from multiple perspectives.

### Exploratory data analysis

- Distribution of fraudulent and legitimate transactions.
- Fraud counts across transaction types.
- Transaction amount distributions.
- Fraud patterns across simulation time steps.
- Comparison of suspicious transaction characteristics.

### Fraud risk analysis

The analysis examines fraud rates by transaction type and investigates sender and receiver balance patterns to identify potentially suspicious behavior.

### Engineered features

In addition to the original transaction attributes, the project creates:

| Feature | Purpose |
|---|---|
| `origin_balance_error` | Measures the discrepancy between the sender's starting balance, transaction amount, and ending balance. |
| `destination_balance_error` | Measures the discrepancy between the receiver's starting balance, transaction amount, and ending balance. |
| `amount_to_origin_balance` | Measures transaction size relative to the sender's starting balance. |
| `origin_balance_zero_after` | Indicates whether the sender's ending balance is zero. |
| `destination_balance_unchanged` | Indicates whether the receiver's balance remains unchanged. |
| `log_amount` | Applies a logarithmic transformation to transaction amount. |

These features help the models capture unusual transaction and balance patterns.

## Statistical Analysis

Statistical analysis is used to investigate relationships between fraud labels, transaction categories, and balance discrepancies.

The workflow produces reports covering:

- Fraud rates by transaction type.
- Balance mismatch rates.
- Statistical test results.
- Summary statistics for fraud-related patterns.

Statistical significance should be interpreted alongside effect sizes, sample sizes, and practical relevance.

## Machine Learning

Two classification algorithms are implemented and compared.

### 1. Logistic Regression

Used as a baseline classification model, with class weighting to address the imbalance between fraudulent and legitimate transactions.

### 2. Random Forest

Used to capture nonlinear relationships and interactions among transaction characteristics, with class weighting to give greater consideration to fraudulent cases.

### Evaluation metrics

- **Precision:** The proportion of transactions flagged as fraud that are actually fraudulent.
- **Recall:** The proportion of fraudulent transactions detected by the model.
- **F1-score:** The harmonic mean of precision and recall.
- **PR-AUC:** Summarizes the precision-recall trade-off across classification thresholds.
- **ROC-AUC:** Measures the model's ability to rank positive cases above negative cases.
- **Confusion matrix:** Shows true positives, false positives, true negatives, and false negatives.

### Current model selection

Random Forest is the current leading model according to the saved comparison report's PR-AUC selection criterion.

**Evaluation limitation:** The current evaluation uses a sampled test set containing all fraud cases and a sample of legitimate transactions. Because this changes the fraud prevalence, the reported precision and PR-AUC should not be interpreted as estimates of performance on the original transaction population. Further validation on a representative test set is needed before making production-performance claims.

## Interactive Dashboard

The Streamlit application provides an interface for exploring the dataset and reviewing fraud analysis results.

Current dashboard functionality includes:

- Key transaction and fraud indicators from the loaded sample.
- Filters for transaction type and fraud label.
- Interactive transaction visualizations.
- Model comparison information.
- Transaction exploration and CSV export.
- An interactive fraud prediction panel.

**Note:** Dashboard figures derived from sampled data represent the loaded sample, not necessarily totals for the entire dataset.

### Run the dashboard

After completing the installation and data preparation steps, execute:

```bash
python -m streamlit run src/dashboard/app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## Installation and Setup

### Prerequisites

- Python 3.10 or a compatible version supported by your dependencies.
- Git.
- Sufficient disk space for the dataset and intermediate Parquet files.

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Financial-Fraud-Intelligence
```

Replace the placeholder with your actual GitHub repository URL.

### 2. Create a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the dataset

Place the downloaded PaySim CSV file at:

```text
data/raw/paysim.csv
```

Ensure the dataset has the expected columns, including `step`, `type`, `amount`, sender and receiver balances, and `isFraud`.

### 5. Prepare the processed data

The feature engineering script expects processed Parquet files matching:

```text
data/processed/paysim_part_*.parquet
```

If those files are not already available, run your data preparation or processing step to generate them from the raw CSV. The exact preprocessing command depends on the script available in your local repository.

### 6. Build features

```bash
python src/features/build_features.py
```

### 7. Train and compare models

```bash
python src/models/train_model.py
```

This trains the configured classifiers and saves the model comparison report and trained model files.

### 8. Inspect saved evaluation metrics

```bash
python src/models/evaluate_model.py
```

### 9. Launch the dashboard

```bash
python -m streamlit run src/dashboard/app.py
```

Follow the steps in order. Training and dashboard execution require the expected processed data, feature files, and model artifacts to be present.

## Results and Outputs

The workflow generates artifacts such as:

- EDA summary statistics.
- Fraud distribution and transaction analysis charts.
- Fraud risk by transaction type.
- Sender balance pattern summaries.
- Statistical test results.
- Trained Logistic Regression and Random Forest models.
- Model comparison metrics.
- An interactive fraud analysis dashboard.

The current saved model comparison selects Random Forest by PR-AUC. Detailed metric values should be reported here only after they have been reviewed and validated on an appropriate test set.

## Limitations and Future Improvements

This project is a research and learning prototype, not a production banking fraud detection system.

Potential improvements include:

- Evaluate models on a test set that preserves the original fraud prevalence.
- Tune the decision threshold using validation data and business costs.
- Analyze false positives and false negatives.
- Add precision-recall curves and model explainability.
- Validate probability calibration.
- Improve automated data validation and reproducibility.
- Add unit tests and a streamlined end-to-end execution pipeline.
- Explore drift detection and monitoring on new transaction data.

## Security and Responsible Use

- The PaySim dataset is synthetic and does not establish real-world banking performance.
- Model-generated fraud scores are not necessarily calibrated probabilities.
- A flagged transaction should be reviewed rather than automatically treated as confirmed fraud.
- Do not commit sensitive information, credentials, or private financial data.
- Keep large datasets and unnecessary generated artifacts out of version control.

## Author

**Dinesh Govind G C**

B.Tech — Computer Science and Engineering (Artificial Intelligence and Machine Learning)

Interested in data analytics, machine learning, fraud detection, and AI engineering.

## License

Choose and add an appropriate open-source license before redistributing this project. If you are unsure which license to use, review the permissions and terms of the dataset separately from the code license.
