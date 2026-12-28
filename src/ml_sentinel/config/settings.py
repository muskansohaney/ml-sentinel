import os
from pathlib import Path

from ml_sentinel.storage import is_postgres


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


def _database_url() -> str:
    """Postgres URL for state shared by API replicas; empty keeps files."""

    value = os.getenv("DATABASE_URL", "").strip()
    if value and not is_postgres(value):
        raise ValueError(
            "DATABASE_URL must start with postgresql:// or postgres://."
        )
    return value


DATABASE_URL = _database_url()
