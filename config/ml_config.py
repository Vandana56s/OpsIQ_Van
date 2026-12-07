
from datetime import date


# Historical data boundaries
DATA_START_DATE = date(2017, 2, 1)
DATA_END_DATE = date(2018, 8, 21)


# Forecasting configuration
FORECAST_HORIZON = 30
VALIDATION_FOLDS = 3
TEST_DAYS = 30


# Historical demand features
LAGS = (1, 2, 3, 7, 14, 28)

ROLLING_WINDOWS = (7, 14, 28)

STD_WINDOWS = (7, 28)


# Reproducibility
RANDOM_STATE = 42


# Dataset columns
DATE_COLUMN = "demand_date"
TARGET_COLUMN = "total_orders"


# Feature warm-up period
MAX_LOOKBACK = max(
    *LAGS,
    *ROLLING_WINDOWS,
    *STD_WINDOWS
)


# Fixed reference for trend features
TREND_ORIGIN = DATA_START_DATE


# Country for calendar features
HOLIDAY_COUNTRY = "BR"
