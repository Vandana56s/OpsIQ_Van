
from config.ml_config import (
    DATA_START_DATE,
    DATA_END_DATE,
)


ANOMALY_START_DATE = DATA_START_DATE

ANOMALY_END_DATE = DATA_END_DATE

LOOKBACK_WEEKS = 8

MIN_HISTORY_WEEKS = 4

Z_SCORE_THRESHOLD = 3.0

MIN_RATE_DENOMINATOR = 50

MONITORED_METRICS = (

    "total_orders",

    "gmv",

    "cancellation_rate",

    "average_order_value",
)
ISOLATION_N_ESTIMATORS = 100

ISOLATION_CONTAMINATION = 0.05

ISOLATION_MIN_TRAIN_DAYS = 120

ISOLATION_TRAIN_WINDOW = 180

ISOLATION_REFIT_INTERVAL = 30

ISOLATION_RANDOM_STATE = 42
SYNTHETIC_RANDOM_STATE = 42

SYNTHETIC_SAMPLES_PER_SCENARIO = 10

SYNTHETIC_SCENARIOS = (
    "demand_spike",
    "demand_drop",
    "gmv_drop",
    "cancellation_spike",
    "aov_spike",
    "combined_deterioration",
)