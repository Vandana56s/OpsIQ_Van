
import pandas as pd
import numpy as np

from backend.services.database import get_connection

from config.settings import REPORTS_DIR

from config.ml_config import (
    DATA_START_DATE,
    DATA_END_DATE,
    DATE_COLUMN,
    TARGET_COLUMN,
    MAX_LOOKBACK,
    FORECAST_HORIZON,
    VALIDATION_FOLDS,
    TEST_DAYS,
)


ML_REPORTS_DIR = REPORTS_DIR / "ml"

ML_REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def load_demand_data(
    start_date=DATA_START_DATE,
    end_date=DATA_END_DATE
) -> pd.DataFrame:
    """Load historical demand from DuckDB."""

    query = """
        SELECT
            demand_date,
            total_orders

        FROM analytics.daily_demand

        WHERE demand_date BETWEEN ? AND ?

        ORDER BY demand_date
    """

    with get_connection() as conn:

        df = conn.execute(
            query,
            [start_date, end_date]
        ).df()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN]
    )

    return df


def validate_demand_data(
    df: pd.DataFrame
) -> None:
    """Validate the daily demand dataset."""

    required_columns = {
        DATE_COLUMN,
        TARGET_COLUMN
    }

    if not required_columns.issubset(
        df.columns
    ):
        raise ValueError(
            "Required columns are missing."
        )

    if df.empty:
        raise ValueError(
            "Demand dataset is empty."
        )

    if df[DATE_COLUMN].isna().any():
        raise ValueError(
            "Missing demand dates detected."
        )

    if df[DATE_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate demand dates detected."
        )

    if not df[DATE_COLUMN].is_monotonic_increasing:
        raise ValueError(
            "Demand dates are not sorted."
        )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Missing target values detected."
        )

    values = df[TARGET_COLUMN].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite demand values detected."
        )

    if (values < 0).any():
        raise ValueError(
            "Negative demand values detected."
        )

    expected_dates = pd.date_range(
        start=df[DATE_COLUMN].min(),
        end=df[DATE_COLUMN].max(),
        freq="D"
    )

    actual_dates = pd.DatetimeIndex(
        df[DATE_COLUMN]
    )

    if not actual_dates.equals(expected_dates):
        raise ValueError(
            "Missing calendar dates detected."
        )

    minimum_rows = (
        MAX_LOOKBACK
        + VALIDATION_FOLDS * FORECAST_HORIZON
        + TEST_DAYS
        + 1
    )

    if len(df) < minimum_rows:
        raise ValueError(
            "Insufficient historical observations."
        )

    print("PASS: Demand dataset validation")


def prepare_dataset() -> pd.DataFrame:
    """Load, validate and export the dataset."""

    df = load_demand_data()

    validate_demand_data(df)

    if (
        df[DATE_COLUMN].min().date()
        != DATA_START_DATE
        or df[DATE_COLUMN].max().date()
        != DATA_END_DATE
    ):
        raise ValueError(
            "Dataset boundaries do not match configuration."
        )

    output_path = (
        ML_REPORTS_DIR / "forecast_dataset.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nFORECAST DATASET SUMMARY\n")

    print(f"Total rows: {len(df)}")

    print(
        f"Start date: {df[DATE_COLUMN].min().date()}"
    )

    print(
        f"End date: {df[DATE_COLUMN].max().date()}"
    )

    print(
        f"Total orders: {df[TARGET_COLUMN].sum():,}"
    )

    print(
        f"Average daily demand: "
        f"{df[TARGET_COLUMN].mean():.2f}"
    )

    print("\nDEMAND STATISTICS\n")

    print(df[TARGET_COLUMN].describe())

    print(f"\nDataset saved to: {output_path}")

    return df


if __name__ == "__main__":

    prepare_dataset()
