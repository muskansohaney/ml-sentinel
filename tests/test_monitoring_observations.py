import pytest

from ml_sentinel.monitoring.observations import (
    load_labeled_observations,
    load_recent_predictions,
    load_recent_latency,
    record_prediction,
)


def test_load_recent_predictions_limits_rows_and_scopes_quality_by_version(
    store,
):
    database_path = store

    for index in range(5):
        record_prediction(
            database_path,
            {
                "temperature": float(index),
                "pressure": float(index + 1),
                "vibration": float(index + 2),
                "load": float(index + 3),
            },
            prediction=index % 2,
            actual_target=(index + 1) % 2,
            model_version="previous" if index == 3 else "current",
        )

    observations, quality = load_recent_predictions(
        database_path,
        "current",
        limit=3,
    )

    assert len(observations) == 3
    assert observations["temperature"].tolist() == [2.0, 3.0, 4.0]
    assert quality.correct == 0
    assert quality.incorrect == 2


def test_load_recent_predictions_without_database_returns_empty_data(tmp_path):
    observations, quality = load_recent_predictions(
        tmp_path / "missing.sqlite3",
        "current",
    )

    assert observations.empty
    assert quality.accuracy is None


def test_record_prediction_bounds_local_observation_history(
    store,
    monkeypatch,
):
    import ml_sentinel.monitoring.observations as observations_module

    monkeypatch.setattr(observations_module, "MAX_PRODUCTION_OBSERVATIONS", 2)
    database_path = store

    for index in range(3):
        record_prediction(
            database_path,
            {
                "temperature": float(index),
                "pressure": float(index),
                "vibration": float(index),
                "load": float(index),
            },
            prediction=0,
            actual_target=None,
            model_version="current",
        )

    production_data, _ = load_recent_predictions(
        database_path,
        "current",
    )

    assert production_data["temperature"].tolist() == [1.0, 2.0]


def test_record_prediction_rejects_missing_features(tmp_path):
    with pytest.raises(ValueError, match="Missing prediction features"):
        record_prediction(
            tmp_path / "monitoring.sqlite3",
            {"temperature": 50.0},
            prediction=0,
            actual_target=None,
            model_version="1",
        )


def test_load_recent_latency_returns_average_and_p95(store):
    database_path = store

    for latency_ms in (100.0, 200.0, 300.0, 600.0):
        record_prediction(
            database_path,
            {
                "temperature": 50.0,
                "pressure": 100.0,
                "vibration": 0.5,
                "load": 50.0,
            },
            prediction=0,
            actual_target=0,
            model_version="current",
            latency_ms=latency_ms,
        )

    average, p95 = load_recent_latency(database_path, "current")

    assert average == 300.0
    assert p95 == 600.0


def test_shadow_comparison_uses_matching_labeled_requests(store):
    from ml_sentinel.monitoring.observations import load_shadow_comparison

    database_path = store
    features = {
        "temperature": 50.0,
        "pressure": 100.0,
        "vibration": 0.5,
        "load": 70.0,
    }
    # (prediction, actual, shadow prediction, shadow version)
    rows = [
        (1, 1, 1, "2"),
        (1, 1, 0, "2"),
        (0, 1, 1, "2"),
        (1, None, 0, "2"),  # unlabeled: excluded
        (1, 1, 0, "3"),  # other candidate: excluded
        (1, 1, None, None),  # not shadow scored: excluded
    ]
    for prediction, actual, shadow, shadow_version in rows:
        record_prediction(
            database_path,
            features,
            prediction,
            actual,
            "1",
            shadow_prediction=shadow,
            shadow_model_version=shadow_version,
        )

    production, shadow = load_shadow_comparison(database_path, "1", "2")

    assert (production.correct, production.incorrect) == (2, 1)
    assert (shadow.correct, shadow.incorrect) == (2, 1)


def test_older_database_gains_shadow_columns(tmp_path):
    import sqlite3

    database_path = tmp_path / "observations.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE prediction_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                "temperature" REAL NOT NULL,
                "pressure" REAL NOT NULL,
                "vibration" REAL NOT NULL,
                "load" REAL NOT NULL,
                prediction INTEGER NOT NULL,
                actual_target INTEGER,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    record_prediction(
        database_path,
        {"temperature": 50.0, "pressure": 100.0, "vibration": 0.5, "load": 70.0},
        1,
        1,
        "1",
        shadow_prediction=0,
        shadow_model_version="2",
    )

    with sqlite3.connect(database_path) as connection:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(prediction_observations)"
            )
        }
    assert {"latency_ms", "shadow_prediction", "shadow_model_version"} <= columns


def test_observation_store_closes_its_connections(tmp_path, monkeypatch):
    import sqlite3

    import ml_sentinel.monitoring.observations as observations

    opened = []
    real_connect = sqlite3.connect

    def tracking_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        opened.append(connection)
        return connection

    import ml_sentinel.storage as storage

    monkeypatch.setattr(storage.sqlite3, "connect", tracking_connect)
    database_path = tmp_path / "observations.sqlite3"
    features = {column: 1.0 for column in observations.FEATURE_COLUMNS}

    observations.record_prediction(database_path, features, 1, 1, "1", 2.0)
    observations.load_recent_predictions(database_path, "1")
    observations.load_recent_latency(database_path, "1")
    observations.load_shadow_comparison(database_path, "1", "2")

    assert len(opened) == 4
    for connection in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")


def test_shadow_comparison_includes_requests_the_candidate_served(store):
    from ml_sentinel.monitoring.observations import load_shadow_comparison

    database_path = store
    features = {
        "temperature": 50.0,
        "pressure": 100.0,
        "vibration": 0.5,
        "load": 70.0,
    }
    # (served version, prediction, actual, other prediction, other version)
    rows = [
        ("1", 1, 1, 0, "2"),  # production served, candidate wrong
        ("2", 0, 1, 1, "1"),  # candidate served and wrong, production right
        ("2", 1, 1, 0, "1"),  # candidate served and right, production wrong
        ("2", 1, 1, 1, "3"),  # other pair of versions: excluded
    ]
    for served, prediction, actual, other, other_version in rows:
        record_prediction(
            database_path,
            features,
            prediction,
            actual,
            served,
            shadow_prediction=other,
            shadow_model_version=other_version,
        )

    production, shadow = load_shadow_comparison(database_path, "1", "2")

    assert (production.correct, production.incorrect) == (2, 1)
    assert (shadow.correct, shadow.incorrect) == (1, 2)


def test_labeled_observations_are_recent_labeled_rows_oldest_first(store, tmp_path):
    assert list(load_labeled_observations(tmp_path / "missing.sqlite3").columns) == [
        "temperature", "pressure", "vibration", "load", "target",
    ]

    for index in range(6):
        record_prediction(
            store,
            {"temperature": float(index), "pressure": 1.0, "vibration": 0.1, "load": 0.5},
            prediction=1,
            # Rows 1 and 4 never received a label.
            actual_target=None if index in (1, 4) else index % 2,
            model_version="1",
        )

    labeled = load_labeled_observations(store)
    assert labeled["temperature"].tolist() == [0.0, 2.0, 3.0, 5.0]
    assert labeled["target"].tolist() == [0, 0, 1, 1]
    assert str(labeled["target"].dtype).startswith("int")

    newest = load_labeled_observations(store, limit=2)
    assert newest["temperature"].tolist() == [3.0, 5.0]
    with pytest.raises(ValueError, match="at least one"):
        load_labeled_observations(store, limit=0)
