
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = BASE_DIR / "data" / "raw"


def inspect_dataset():

    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not csv_files:
        print("No CSV files found.")
        return

    print(f"Total CSV files: {len(csv_files)}")

    for file in csv_files:

        df = pd.read_csv(file)

        print("\n" + "=" * 60)

        print(f"File: {file.name}")

        print(f"Rows: {df.shape[0]}")

        print(f"Columns: {df.shape[1]}")

        print("\nColumn names:")

        print(df.columns.tolist())

        print("\nMissing values:")

        print(df.isnull().sum())

        print(f"\nDuplicate rows: {df.duplicated().sum()}")

        print("\nData types:")

        print(df.dtypes)

        print("\nSample records:")

        print(df.head(3))

        del df


if __name__ == "__main__":
    inspect_dataset()
