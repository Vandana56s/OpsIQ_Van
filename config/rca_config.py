from config.settings import REPORTS_DIR


RCA_REPORTS_DIR = REPORTS_DIR / "rca"

RCA_REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RCA_BASELINE_WEEKS = 4

RCA_MIN_BASELINE_DAYS = 4

RCA_TOP_DRIVERS = 5

RCA_CURRENCY = "BRL"