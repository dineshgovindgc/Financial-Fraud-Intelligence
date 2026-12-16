
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

files = sorted(DATA_DIR.glob("paysim_part_*.parquet"))

if not files:
    raise FileNotFoundError(
        "No processed Parquet files found. "
        "Run python -m src.data.clean_data first."
    )

total_rows = 0

for file in files:
    df = pd.read_parquet(file)

    total_rows += len(df)

    print(f"\nFile: {file.name}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(df.dtypes)
    print(df.head(3).to_string(index=False))

print("\n--- FINAL VERIFICATION ---")
print(f"Parquet files: {len(files)}")
print(f"Total processed rows: {total_rows:,}")
