import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data"

REFERENCE_DATA_DIR = DATA_DIR / "reference"
PRODUCTION_DATA_DIR = DATA_DIR / "production"


def _path_setting(name: str, default: Path) -> Path:
    """Read a path from the environment, for containers that mount data."""

    value = os.getenv(name)
    return Path(value) if value else default


REFERENCE_DATA_PATH = _path_setting(
    "REFERENCE_DATA_PATH", REFERENCE_DATA_DIR / "reference.csv"
)
PRODUCTION_DATA_PATH = PRODUCTION_DATA_DIR / "production.csv"
MONITORING_DB_PATH = _path_setting(
    "MONITORING_DB_PATH", PROJECT_ROOT / "logs" / "monitoring.sqlite3"
)
DECISION_LOG_PATH = _path_setting(
    "DECISION_LOG_PATH", PROJECT_ROOT / "logs" / "decisions.jsonl"
)
