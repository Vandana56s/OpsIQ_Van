
import numpy as np
import pandas as pd
import holidays

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    LAGS,
    ROLLING_WINDOWS,
    STD_WINDOWS,
    MAX_LOOKBACK,
    TREND_ORIGIN,
    HOLIDAY_COUNTRY,
)


FEATURE_COLUMNS = (
    [f"lag_{lag}" for lag in LAGS]

    + [
        f"rolling_mean_{window}"
        for window in ROLLING_WINDOWS
    ]

    + [
        f"rolling_std_{window}"
        for window in STD_WINDOWS
    ]

    + [
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "is_holiday",
        "is_black_friday",
        "is_black_friday_weekend",
        "is_cyber_monday",
        "day_of_week_sin",
        "day_of_week_cos",
        "month_sin",
        "month_cos",
        "trend_index",
    ]
)

def add_calendar_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Generate features known in advance."""

    df = df.copy()

    dates = pd.to_datetime(
        df[DATE_COLUMN]
    )

    df["day_of_week"] = dates.dt.day_of_week

    df["day_of_month"] = dates.dt.day

    df["month"] = dates.dt.month

    df["is_weekend"] = (
        dates.dt.day_of_week >= 5
    ).astype(int)

    years = sorted(
        dates.dt.year.unique().tolist()
    )

    brazil_holidays = holidays.country_holidays(
        HOLIDAY_COUNTRY,
        years=years
    )

    df["is_holiday"] = (
        dates.dt.date
        .map(lambda day: day in brazil_holidays)
        .astype(int)
    )

    black_fridays = set()

    black_friday_weekends = set()

    cyber_mondays = set()

    for year in years:

        november_first = pd.Timestamp(
            year=int(year),
            month=11,
            day=1
        )

        days_until_thursday = (
            3 - november_first.day_of_week
        ) % 7

        thanksgiving = (
            november_first
            + pd.Timedelta(
                days=days_until_thursday + 21
            )
        )

        black_friday = (
            thanksgiving
            + pd.Timedelta(days=1)
        )

        black_fridays.add(
            black_friday.date()
        )

        for offset in (1, 2):

            weekend_date = (
                black_friday
                + pd.Timedelta(days=offset)
            )

            black_friday_weekends.add(
                weekend_date.date()
            )

        cyber_mondays.add(
            (
                black_friday
                + pd.Timedelta(days=3)
            ).date()
        )

    df["is_black_friday"] = (
        dates.dt.date
        .isin(black_fridays)
        .astype(int)
    )

    df["is_black_friday_weekend"] = (
        dates.dt.date
        .isin(black_friday_weekends)
        .astype(int)
    )

    df["is_cyber_monday"] = (
        dates.dt.date
        .isin(cyber_mondays)
        .astype(int)
    )

    df["day_of_week_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_of_week_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["trend_index"] = (
        dates - pd.Timestamp(TREND_ORIGIN)
    ).dt.days

    return df

def add_lag_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Create historical demand lag features."""

    df = df.copy()

    for lag in LAGS:

        df[f"lag_{lag}"] = (
            df[TARGET_COLUMN].shift(lag)
        )

    return df


def add_rolling_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Create leakage-safe rolling statistics."""

    df = df.copy()

    historical_demand = (
        df[TARGET_COLUMN].shift(1)
    )

    for window in ROLLING_WINDOWS:

        df[f"rolling_mean_{window}"] = (
            historical_demand
            .rolling(
                window=window,
                min_periods=window
            )
            .mean()
        )

    for window in STD_WINDOWS:

        df[f"rolling_std_{window}"] = (
            historical_demand
            .rolling(
                window=window,
                min_periods=window
            )
            .std(ddof=0)
        )

    return df

def build_features(
    df: pd.DataFrame,
    drop_missing: bool = True
) -> pd.DataFrame:
    """Build the complete forecasting feature set."""

    df = df.copy()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN]
    )

    df = df.sort_values(
        DATE_COLUMN
    ).reset_index(drop=True)

    if df[DATE_COLUMN].isna().any():

        raise ValueError(
            "Missing feature dates detected."
        )

    if df[DATE_COLUMN].duplicated().any():

        raise ValueError(
            "Duplicate feature dates detected."
        )

    if not df[DATE_COLUMN].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():

        raise ValueError(
            "Feature dates must be continuous."
        )

    df = add_calendar_features(df)

    df = add_lag_features(df)

    df = add_rolling_features(df)

    if drop_missing:

        df = df.dropna(
            subset=FEATURE_COLUMNS
        ).reset_index(drop=True)

    return df


def get_feature_target(
    df: pd.DataFrame
):
    """Separate model features and target."""

    X = df[FEATURE_COLUMNS].copy()

    y = df[TARGET_COLUMN].copy()

    if X.isna().any().any():

        raise ValueError(
            "Missing feature values detected."
        )

    if y.isna().any():

        raise ValueError(
            "Missing target values detected."
        )

    return X, y

def build_next_day_features(
    history: pd.DataFrame
) -> pd.DataFrame:
    """Generate features for the next unknown day."""

    history = history[
        [DATE_COLUMN, TARGET_COLUMN]
    ].copy()

    history[DATE_COLUMN] = pd.to_datetime(
        history[DATE_COLUMN]
    )

    history = history.sort_values(
        DATE_COLUMN
    ).reset_index(drop=True)

    if len(history) < MAX_LOOKBACK:

        raise ValueError(
            f"At least {MAX_LOOKBACK} historical "
            "observations are required."
        )

    if not np.isfinite(
        history[TARGET_COLUMN].to_numpy()
    ).all():

        raise ValueError(
            "Invalid historical demand values."
        )

    if (history[TARGET_COLUMN] < 0).any():

        raise ValueError(
            "Historical demand cannot be negative."
        )

    next_date = (
        history[DATE_COLUMN].iloc[-1]
        + pd.Timedelta(days=1)
    )

    recent_history = history.tail(
        MAX_LOOKBACK
    ).copy()

    future_row = pd.DataFrame({
        DATE_COLUMN: [next_date],
        TARGET_COLUMN: [np.nan]
    })

    extended = pd.concat(
        [recent_history, future_row],
        ignore_index=True
    )

    features = build_features(
        extended,
        drop_missing=False
    )

    next_features = features.iloc[
        [-1]
    ][FEATURE_COLUMNS].copy()

    if next_features.isna().any().any():

        raise ValueError(
            "Unable to construct future features."
        )

    return next_features
