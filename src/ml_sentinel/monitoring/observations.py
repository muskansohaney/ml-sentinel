from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml_sentinel.data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from ml_sentinel.monitoring.signals import QualitySnapshot
from ml_sentinel.storage import (
    Connection,
    connect,
    database_exists,
    ensure_schema_once,
)


MAX_PRODUCTION_OBSERVATIONS = 1000
MIN_PRODUCTION_OBSERVATIONS = 30


def _connect(database: str | Path):
    """Open the observation store: a SQLite path or a Postgres URL."""

    return connect(database)


def _create_schema(connection: Connection) -> None:
    if connection.postgres:
        feature_columns = ", ".join(
            f'"{column}" DOUBLE PRECISION NOT NULL'
            for column in FEATURE_COLUMNS
        )
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS prediction_observations (
                id BIGSERIAL PRIMARY KEY,
                {feature_columns},
                prediction INTEGER NOT NULL,
                actual_target INTEGER,
                model_version TEXT NOT NULL,
                latency_ms DOUBLE PRECISION,
                shadow_prediction INTEGER,
                shadow_model_version TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        return

    feature_columns = ", ".join(
        f'"{column}" REAL NOT NULL' for column in FEATURE_COLUMNS
    )
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS prediction_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            {feature_columns},
            prediction INTEGER NOT NULL,
            actual_target INTEGER,
            model_version TEXT NOT NULL,
            latency_ms REAL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    columns = {
        row[1]
        for row in connection.execute(
            "PRAGMA table_info(prediction_observations)"
        )
    }
    added_columns = {
        "latency_ms": "REAL",
        "shadow_prediction": "INTEGER",
        "shadow_model_version": "TEXT",
    }
    for column, column_type in added_columns.items():
        if column not in columns:
            connection.execute(
                "ALTER TABLE prediction_observations "
                f"ADD COLUMN {column} {column_type}"
            )


def _ensure_schema(connection: Connection, database: str | Path) -> None:
    ensure_schema_once(
        connection, database, "prediction_observations", _create_schema
    )


def record_prediction(
    database_path: str | Path,
    features: dict[str, float],
    prediction: int,
    actual_target: int | None,
    model_version: str,
    latency_ms: float | None = None,
    *,
    shadow_prediction: int | None = None,
    shadow_model_version: str | None = None,
) -> None:
    missing_features = [
        column for column in FEATURE_COLUMNS if column not in features
    ]
    if missing_features:
        raise ValueError(f"Missing prediction features: {missing_features}")

    placeholders = ", ".join("?" for _ in range(len(FEATURE_COLUMNS) + 6))
    insert_columns = ", ".join(
        [
            *(f'"{column}"' for column in FEATURE_COLUMNS),
            "prediction",
            "actual_target",
            "model_version",
            "latency_ms",
            "shadow_prediction",
            "shadow_model_version",
        ]
    )
    values = [float(features[column]) for column in FEATURE_COLUMNS]
    values.extend(
        [
            prediction,
            actual_target,
            model_version,
            latency_ms,
            shadow_prediction,
            shadow_model_version,
        ]
    )

    with _connect(database_path) as connection:
        _ensure_schema(connection, database_path)
        connection.execute(
            f"""
            INSERT INTO prediction_observations ({insert_columns})
            VALUES ({placeholders})
            """,
            values,
        )
        # Keep the newest rows: delete everything at or below the id just
        # past the retained window. The id index makes this cheap, and it
        # deletes nothing while the window is not yet full.
        connection.execute(
            """
            DELETE FROM prediction_observations
            WHERE id <= (
                SELECT id
                FROM prediction_observations
                ORDER BY id DESC
                LIMIT 1 OFFSET ?
            )
            """,
            (MAX_PRODUCTION_OBSERVATIONS,),
        )


def load_recent_predictions(
    database_path: str | Path,
    model_version: str,
    *,
    limit: int = MAX_PRODUCTION_OBSERVATIONS,
) -> tuple[pd.DataFrame, QualitySnapshot]:
    if limit < 1:
        raise ValueError("Observation limit must be at least one.")

    columns = [*FEATURE_COLUMNS, "prediction", "actual_target", "model_version"]
    if not database_exists(database_path):
        return pd.DataFrame(columns=columns), QualitySnapshot()

    feature_names = ", ".join(f'"{column}"' for column in FEATURE_COLUMNS)
    with _connect(database_path) as connection:
        _ensure_schema(connection, database_path)
        rows = connection.execute(
            f"""
            SELECT {feature_names}, prediction, actual_target, model_version
            FROM prediction_observations
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    rows.reverse()
    observations = pd.DataFrame(rows, columns=columns)
    current_model = observations[
        (observations["model_version"] == model_version)
        & observations["actual_target"].notna()
    ]
    correct = int(
        (current_model["prediction"] == current_model["actual_target"]).sum()
    )
    incorrect = len(current_model) - correct

    return (
        observations[
            [*FEATURE_COLUMNS, "prediction", "model_version"]
        ],
        QualitySnapshot(correct=correct, incorrect=incorrect),
    )


def load_recent_latency(
    database_path: str | Path,
    model_version: str,
    *,
    limit: int = MAX_PRODUCTION_OBSERVATIONS,
) -> tuple[float | None, float | None]:
    """Return average and P95 latency in milliseconds for recent requests."""

    if limit < 1:
        raise ValueError("Observation limit must be at least one.")

    if not database_exists(database_path):
        return None, None

    with _connect(database_path) as connection:
        _ensure_schema(connection, database_path)
        rows = connection.execute(
            """
            SELECT latency_ms
            FROM prediction_observations
            WHERE model_version = ?
              AND latency_ms IS NOT NULL
            ORDER BY id DESC
            LIMIT ?
            """,
            (model_version, limit),
        ).fetchall()

    if not rows:
        return None, None

    latency_values = sorted(float(row[0]) for row in rows)
    average = sum(latency_values) / len(latency_values)
    percentile_index = (
        max(0, int(round(0.95 * (len(latency_values) - 1))))
    )
    p95 = latency_values[percentile_index]

    return float(average), float(p95)


def load_shadow_comparison(
    database_path: str | Path,
    model_version: str,
    shadow_model_version: str,
    *,
    limit: int = MAX_PRODUCTION_OBSERVATIONS,
) -> tuple[QualitySnapshot, QualitySnapshot]:
    """Return production and shadow quality on the same labeled requests.

    Recent labeled requests that both models scored are compared, whichever
    of the two served the response: requests served by ``model_version``
    and shadow scored by ``shadow_model_version``, and requests the canary
    traffic split sent to ``shadow_model_version`` with ``model_version``
    scored in the shadow.
    """

    if limit < 1:
        raise ValueError("Observation limit must be at least one.")

    if not database_exists(database_path):
        return QualitySnapshot(), QualitySnapshot()

    with _connect(database_path) as connection:
        _ensure_schema(connection, database_path)
        rows = connection.execute(
            """
            SELECT model_version, prediction, shadow_prediction, actual_target
            FROM prediction_observations
            WHERE (
                (model_version = ? AND shadow_model_version = ?)
                OR (model_version = ? AND shadow_model_version = ?)
            )
              AND shadow_prediction IS NOT NULL
              AND actual_target IS NOT NULL
            ORDER BY id DESC
            LIMIT ?
            """,
            (
                model_version,
                shadow_model_version,
                shadow_model_version,
                model_version,
                limit,
            ),
        ).fetchall()

    production_correct = 0
    shadow_correct = 0
    for served_by, prediction, other_prediction, actual_target in rows:
        if served_by == model_version:
            production_prediction, shadow_prediction = (
                prediction,
                other_prediction,
            )
        else:
            production_prediction, shadow_prediction = (
                other_prediction,
                prediction,
            )
        production_correct += production_prediction == actual_target
        shadow_correct += shadow_prediction == actual_target

    return (
        QualitySnapshot(
            correct=production_correct,
            incorrect=len(rows) - production_correct,
        ),
        QualitySnapshot(
            correct=shadow_correct,
            incorrect=len(rows) - shadow_correct,
        ),
    )


def load_labeled_observations(
    database_path: str | Path,
    *,
    limit: int = MAX_PRODUCTION_OBSERVATIONS,
) -> pd.DataFrame:
    """The most recent predictions that received a ground-truth label.

    Returns the feature columns and the label as ``target``, oldest first,
    ready to be added to a training dataset.
    """

    if limit < 1:
        raise ValueError("Observation limit must be at least one.")

    columns = [*FEATURE_COLUMNS, TARGET_COLUMN]
    if not database_exists(database_path):
        return pd.DataFrame(columns=columns)

    feature_names = ", ".join(f'"{column}"' for column in FEATURE_COLUMNS)
    with _connect(database_path) as connection:
        _ensure_schema(connection, database_path)
        rows = connection.execute(
            f"""
            SELECT {feature_names}, actual_target
            FROM prediction_observations
            WHERE actual_target IS NOT NULL
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    rows.reverse()
    labeled = pd.DataFrame(rows, columns=columns)
    labeled[TARGET_COLUMN] = labeled[TARGET_COLUMN].astype(int)
    return labeled
