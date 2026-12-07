
from pathlib import Path


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[1]


# Data directories
DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"


# Database configuration
DATABASE_PATH = PROCESSED_DATA_DIR / "opsiq.duckdb"


# Artifact directories
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_DIR = ARTIFACTS_DIR / "models"

VECTOR_STORE_DIR = ARTIFACTS_DIR / "vector_store"

PLOTS_DIR = ARTIFACTS_DIR / "plots"

REPORTS_DIR = ARTIFACTS_DIR / "reports"


# Logging directory
LOG_DIR = BASE_DIR / "logs"


# Reproducibility
RANDOM_STATE = 42


# Database resource limits
DB_MEMORY_LIMIT = "1GB"

DB_THREADS = 2


# Create directories if they do not exist
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    VECTOR_STORE_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )
