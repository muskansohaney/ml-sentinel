import mlflow
from prometheus_client import generate_latest
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from ml_sentinel.data.generator import DataScenario, generate_data
from ml_sentinel.data.schema import FEATURE_COLUMNS
from ml_sentinel.models.train import train_and_register


def feature_gauge_values(metrics_text, metric_name):
    prefix = f"{metric_name}{{feature="
    values = {}
    for line in metrics_text.splitlines():
        if line.startswith(prefix):
            labels, value = line.split(" ", maxsplit=1)
            feature = labels.split('feature="', maxsplit=1)[1].split(
                '"',
                maxsplit=1,
            )[0]
            values[feature] = float(value)
    return values


@pytest.fixture
def local_mlflow_tracking_uri(tmp_path):
    previous_tracking_uri = mlflow.get_tracking_uri()
    tracking_uri = f"sqlite:///{tmp_path / 'acceptance-mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    # Training uses the "ml-sentinel" experiment. Created here with its own
    # artifact location, its model files stay out of the repository's mlruns/.
    mlflow.create_experiment(
        "ml-sentinel", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    try:
        yield tracking_uri
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_path = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"

    mlflow.set_tracking_uri(tracking_uri)

    client = mlflow.MlflowClient()
    model_name = "ml-sentinel-model"
    # Without an artifact location, MLflow writes model files to ./mlruns in
    # the repository, next to the real registry's artifacts.
    mlflow.create_experiment(
        "serving-test", artifact_location=(db_path.parent / "artifacts").as_uri()
    )
    mlflow.set_experiment("serving-test")
    X, y = make_classification(
        n_samples=100,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )

    model = LogisticRegression(random_state=42)
    model.fit(pd.DataFrame(X, columns=FEATURE_COLUMNS), y)

    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(
            model,
            name="model",
        )
        model_uri = f"runs:/{run.info.run_id}/model"

    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=model_name,
    )

    client.set_registered_model_alias(
        name=model_name,
        alias="production",
        version=model_version.version,
    )

    import ml_sentinel.serving.app as app_module

    monitoring_dir = tmp_path_factory.mktemp("monitoring")
    app_module.MONITORING_DB_PATH = monitoring_dir / "observations.sqlite3"
    app_module.DECISION_LOG_PATH = monitoring_dir / "decisions.jsonl"
    # Tests replace the served model directly; refresh is opted into per test.
    app_module.MODEL_REFRESH_INTERVAL_SECONDS = float("inf")
    return TestClient(app_module.app)


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_name"] == "ml-sentinel-model"
    assert data["model_version"].isdigit()


def test_predict(client):
    response = client.post(
        "/predict",
        json={
            "temperature": 50.0,
            "pressure": 100.0,
            "vibration": 0.5,
            "load": 50.0,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert data["model_name"] == "ml-sentinel-model"
    assert data["model_version"].isdigit()
    assert data["latency_ms"] >= 0

def test_predict_with_actual_target_records_quality(client):
    response = client.post(
        "/predict",
        json={
            "temperature": 50.0,
            "pressure": 100.0,
            "vibration": 0.5,
            "load": 50.0,
            "actual_target": 0,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert data["model_name"] == "ml-sentinel-model"
    assert data["model_version"].isdigit()


def test_monitoring_drift_requires_minimum_observations(
    client,
    tmp_path,
    monkeypatch,
):
    import ml_sentinel.serving.app as app_module

    reference_path = tmp_path / "reference.csv"
    pd.DataFrame(
        {
            "temperature": [50, 51, 49, 50, 52],
            "pressure": [100, 101, 99, 100, 102],
            "vibration": [0.5, 0.51, 0.49, 0.5, 0.52],
            "load": [50, 51, 49, 50, 52],
        }
    ).to_csv(reference_path, index=False)
    monkeypatch.setattr(
        app_module,
        "REFERENCE_DATA_PATH",
        reference_path,
    )
    monkeypatch.setattr(
        app_module,
        "MONITORING_DB_PATH",
        tmp_path / "observations.sqlite3",
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 200
    data = response.json()
    assert data["monitoring_status"] == "insufficient_data"
    assert data["observation_count"] == 0
    assert data["policy_action"] is None
    assert data["policy_reason"] is None
    assert data["prediction_drift"]["drift_score"] is None
    assert data["average_latency_ms"] is None
    assert data["p95_latency_ms"] is None
    assert data["model_health_score"] is None
    metrics = client.get("/metrics").text
    assert "ml_sentinel_monitoring_observation_count 0.0" in metrics
    assert "ml_sentinel_monitoring_evaluated 0.0" in metrics
    score_values = feature_gauge_values(
        metrics,
        "ml_sentinel_feature_drift_score",
    )
    assert set(score_values) == {
        "temperature",
        "pressure",
        "vibration",
        "load",
    }
    assert all(np.isnan(score) for score in score_values.values())


def test_monitoring_drift_uses_recent_prediction_requests(
    client,
    tmp_path,
    monkeypatch,
    store,
):
    import ml_sentinel.serving.app as app_module

    class ConstantModel:
        def predict(self, features):
            return np.zeros(len(features), dtype=int)

    reference_path = tmp_path / "reference.csv"
    pd.DataFrame(
        {
            "temperature": np.linspace(48, 52, 200),
            "pressure": np.linspace(96, 104, 200),
            "vibration": np.linspace(0.45, 0.55, 200),
            "load": np.linspace(45, 55, 200),
        }
    ).to_csv(reference_path, index=False)
    monkeypatch.setattr(app_module, "REFERENCE_DATA_PATH", reference_path)
    monkeypatch.setattr(app_module, "MODEL", ConstantModel())
    # Runs on a SQLite file and on Postgres, as replicas would use it.
    monkeypatch.setattr(app_module, "MONITORING_DB_PATH", store)

    for index in range(30):
        prediction_response = client.post(
            "/predict",
            json={
                "temperature": 70 + index * 0.1,
                "pressure": 120 + index * 0.2,
                "vibration": 0.8 + index * 0.01,
                "load": 70 + index * 0.2,
                "actual_target": 0,
            },
        )
        assert prediction_response.status_code == 200

    response = client.get("/monitoring/drift")

    assert response.status_code == 200
    data = response.json()
    assert data["monitoring_status"] == "evaluated"
    assert data["observation_count"] == 30
    assert data["quality_observation_count"] == 30
    assert data["drift_detected"] is True
    assert data["drifted_feature_count"] >= 2
    assert data["total_feature_count"] == 4
    assert data["drift_share"] >= data["drift_share_threshold"]
    assert data["model_quality"] is not None
    assert data["model_quality"] == 1.0
    assert data["policy_action"] == "RETRAIN"
    assert data["policy_reason"] in {
        "feature_drift_detected",
        "feature_and_prediction_drift_detected",
    }
    assert data["average_latency_ms"] is not None
    assert data["p95_latency_ms"] is not None
    assert data["model_health_score"] is not None
    assert set(data["features"]) == {
        "temperature",
        "pressure",
        "vibration",
        "load",
    }
    metrics = client.get("/metrics").text
    assert "ml_sentinel_monitoring_observation_count 30.0" in metrics
    assert "ml_sentinel_monitoring_quality_observation_count 30.0" in metrics
    assert "ml_sentinel_monitoring_last_evaluation_timestamp_seconds" in metrics
    score_values = feature_gauge_values(
        metrics,
        "ml_sentinel_feature_drift_score",
    )
    drift_values = feature_gauge_values(
        metrics,
        "ml_sentinel_feature_drift_detected",
    )
    assert set(score_values) == set(data["features"])
    assert set(drift_values) == set(data["features"])
    for feature, details in data["features"].items():
        assert score_values[feature] == pytest.approx(details["drift_score"])
        assert drift_values[feature] == float(details["drift_detected"])
    assert (
        f"ml_sentinel_monitoring_drift_share {data['drift_share']}"
        in metrics
    )
    assert "ml_sentinel_monitoring_evaluated 1.0" in metrics
    assert "ml_sentinel_drift_detected 1.0" in metrics
    assert "ml_sentinel_drifted_feature_count" in metrics
    assert "ml_sentinel_model_quality 1.0" in metrics
    assert "ml_sentinel_prediction_drift_score" in metrics
    assert "ml_sentinel_prediction_drift_detected" in metrics


def test_local_mlflow_train_register_serve_monitor_flow(
    client,
    tmp_path,
    monkeypatch,
    local_mlflow_tracking_uri,
):
    import ml_sentinel.serving.app as app_module

    training_data = generate_data(
        n_samples=250,
        scenario=DataScenario.NORMAL,
        seed=42,
    )
    training_path = tmp_path / "training.csv"
    training_data.to_csv(training_path, index=False)
    training_result = train_and_register(
        data_path=training_path,
        output_path=tmp_path / "model.joblib",
        tracking_uri=local_mlflow_tracking_uri,
    )

    registry_client = mlflow.MlflowClient()
    registry_client.set_registered_model_alias(
        name=training_result["model_name"],
        alias="production",
        version=training_result["model_version"],
    )
    model = mlflow.sklearn.load_model(
        f"models:/{training_result['model_name']}@production"
    )

    reference_data = generate_data(
        n_samples=500,
        scenario=DataScenario.NORMAL,
        seed=43,
    )
    reference_path = tmp_path / "reference.csv"
    reference_data[FEATURE_COLUMNS].to_csv(reference_path, index=False)
    monitoring_path = tmp_path / "monitoring.sqlite3"

    monkeypatch.setattr(app_module, "MODEL", model)
    monkeypatch.setattr(
        app_module,
        "MODEL_VERSION",
        training_result["model_version"],
    )
    monkeypatch.setattr(app_module, "REFERENCE_DATA_PATH", reference_path)
    monkeypatch.setattr(
        app_module,
        "MONITORING_DB_PATH",
        monitoring_path,
    )

    for row in reference_data.iloc[:30].itertuples(index=False):
        response = client.post(
            "/predict",
            json={
                "temperature": row.temperature,
                "pressure": row.pressure,
                "vibration": row.vibration,
                "load": row.load,
                "actual_target": int(row.target),
            },
        )
        assert response.status_code == 200

    monitoring_response = client.get("/monitoring/drift")
    assert monitoring_response.status_code == 200
    monitoring = monitoring_response.json()

    assert monitoring["monitoring_status"] == "evaluated"
    assert monitoring["observation_count"] == 30
    assert monitoring["quality_observation_count"] == 30
    assert monitoring["model_quality"] is not None
    assert monitoring["model_health_score"] is not None
    assert monitoring["policy_action"] in {
        "KEEP",
        "RETRAIN",
        "ROLLBACK",
    }


def test_monitoring_drift_reports_model_age_from_registry(client):
    data = client.get("/monitoring/drift").json()

    # The fixture registers the production model during this test session.
    assert data["model_age_days"] is not None
    assert 0.0 <= data["model_age_days"] < 1.0

    metrics_text = client.get("/metrics").text
    age_lines = [
        line
        for line in metrics_text.splitlines()
        if line.startswith("ml_sentinel_model_age_days ")
    ]
    assert len(age_lines) == 1
    assert float(age_lines[0].split()[1]) == pytest.approx(
        data["model_age_days"],
        abs=0.01,
    )


def test_monitoring_drift_retrains_stale_model_on_healthy_traffic(
    client,
    tmp_path,
    monkeypatch,
):
    import time

    import ml_sentinel.serving.app as app_module

    class ConstantModel:
        def predict(self, features):
            return np.zeros(len(features), dtype=int)

    reference = pd.DataFrame(
        {
            "temperature": np.linspace(48, 52, 200),
            "pressure": np.linspace(96, 104, 200),
            "vibration": np.linspace(0.45, 0.55, 200),
            "load": np.linspace(45, 55, 200),
        }
    )
    reference_path = tmp_path / "reference.csv"
    reference.to_csv(reference_path, index=False)
    monkeypatch.setattr(app_module, "REFERENCE_DATA_PATH", reference_path)
    monkeypatch.setattr(app_module, "MODEL", ConstantModel())
    monkeypatch.setattr(
        app_module,
        "MONITORING_DB_PATH",
        tmp_path / "observations.sqlite3",
    )
    monkeypatch.setattr(
        app_module,
        "MODEL_CREATED_AT_MS",
        int((time.time() - 45 * 86_400) * 1000),
    )
    decision_log_path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(app_module, "DECISION_LOG_PATH", decision_log_path)

    sample = reference.iloc[np.linspace(0, len(reference) - 1, 30).astype(int)]
    for row in sample.itertuples(index=False):
        response = client.post(
            "/predict",
            json={
                "temperature": row.temperature,
                "pressure": row.pressure,
                "vibration": row.vibration,
                "load": row.load,
                "actual_target": 0,
            },
        )
        assert response.status_code == 200

    data = client.get("/monitoring/drift").json()

    assert data["monitoring_status"] == "evaluated"
    assert data["drift_detected"] is False
    assert data["model_quality"] == 1.0
    assert data["model_age_days"] == pytest.approx(45.0, abs=0.01)
    assert data["policy_action"] == "RETRAIN"
    assert data["policy_reason"] == "model_age_above_threshold"

    import json

    events = [
        json.loads(line)
        for line in decision_log_path.read_text().splitlines()
    ]
    assert len(events) == 1
    assert events[0]["action"] == "RETRAIN"
    assert events[0]["policy_reason"] == "model_age_above_threshold"
    assert events[0]["status"] == "DRY_RUN"
    assert events[0]["signals"]["model_age_days"] == pytest.approx(
        45.0,
        abs=0.01,
    )


def _register_production_candidate(registry):
    """Register a second model version in the temporary test registry."""

    X, y = make_classification(
        n_samples=100,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=7,
    )
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(
            LogisticRegression(random_state=7).fit(
                pd.DataFrame(X, columns=FEATURE_COLUMNS), y
            ),
            name="model",
        )
    return mlflow.register_model(
        model_uri=f"runs:/{run.info.run_id}/model",
        name="ml-sentinel-model",
    )


@pytest.fixture
def isolated_serving_model(client, monkeypatch):
    """Restore the served model and production alias after a refresh test."""

    import ml_sentinel.serving.app as app_module

    tracking_uri = mlflow.get_tracking_uri()
    # Guard: only move aliases in the temporary registry created by `client`.
    assert tracking_uri.startswith("sqlite:///")
    assert "pytest-of-" in tracking_uri or "/tmp" in tracking_uri

    registry = mlflow.MlflowClient()
    original_version = registry.get_model_version_by_alias(
        name="ml-sentinel-model",
        alias="production",
    ).version
    for name in ("MODEL", "MODEL_VERSION", "MODEL_CREATED_AT_MS"):
        monkeypatch.setattr(app_module, name, getattr(app_module, name))
    monkeypatch.setattr(app_module, "MODEL_REFRESH_INTERVAL_SECONDS", 0.0)

    try:
        yield app_module, registry
    finally:
        registry.set_registered_model_alias(
            name="ml-sentinel-model",
            alias="production",
            version=original_version,
        )


def test_service_reloads_model_when_production_alias_moves(
    client,
    isolated_serving_model,
):
    app_module, registry = isolated_serving_model
    original_version = app_module.MODEL_VERSION
    candidate = _register_production_candidate(registry)
    assert str(candidate.version) != original_version

    registry.set_registered_model_alias(
        name="ml-sentinel-model",
        alias="production",
        version=candidate.version,
    )

    health = client.get("/health").json()
    prediction = client.post(
        "/predict",
        json={
            "temperature": 50.0,
            "pressure": 100.0,
            "vibration": 0.5,
            "load": 70.0,
        },
    ).json()

    assert health["model_version"] == str(candidate.version)
    assert prediction["model_version"] == str(candidate.version)
    assert app_module.MODEL_CREATED_AT_MS == candidate.creation_timestamp


def test_service_keeps_model_when_alias_is_unchanged(
    client,
    isolated_serving_model,
):
    app_module, _ = isolated_serving_model
    served_model = app_module.MODEL

    assert app_module.refresh_model_if_alias_changed() is False
    assert app_module.MODEL is served_model


def test_service_keeps_serving_when_registry_check_fails(
    client,
    isolated_serving_model,
    monkeypatch,
):
    app_module, _ = isolated_serving_model
    served_model = app_module.MODEL
    served_version = app_module.MODEL_VERSION

    class UnavailableRegistry:
        def get_model_version_by_alias(self, **kwargs):
            raise ConnectionError("registry unavailable")

    monkeypatch.setattr(app_module.mlflow, "MlflowClient", UnavailableRegistry)

    assert app_module.refresh_model_if_alias_changed() is False
    assert app_module.MODEL is served_model
    assert client.get("/health").json()["model_version"] == served_version


def test_registry_is_checked_at_most_once_per_interval(
    client,
    isolated_serving_model,
    monkeypatch,
):
    import time

    app_module, _ = isolated_serving_model
    calls = []

    class CountingRegistry:
        def get_model_version_by_alias(self, **kwargs):
            calls.append(kwargs)
            raise ConnectionError("not needed")

    monkeypatch.setattr(app_module.mlflow, "MlflowClient", CountingRegistry)
    monkeypatch.setattr(app_module, "MODEL_REFRESH_INTERVAL_SECONDS", 3600.0)
    monkeypatch.setattr(
        app_module,
        "_last_model_check",
        time.monotonic() - 3601.0,
    )

    for _ in range(3):
        app_module.refresh_model_if_alias_changed()

    # One refresh checks each alias once, however many requests arrive.
    assert [call["alias"] for call in calls] == ["production", "candidate"]



def test_scheduled_monitoring_repeats_and_survives_failures():
    import threading

    import ml_sentinel.serving.app as app_module

    stop_event = threading.Event()
    calls = []

    def evaluate():
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("transient failure")
        if len(calls) >= 3:
            stop_event.set()

    worker = threading.Thread(
        target=app_module.run_scheduled_monitoring,
        args=(stop_event, 0.01, evaluate),
    )
    worker.start()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert len(calls) == 3


def test_scheduled_monitoring_can_be_disabled():
    import threading

    import ml_sentinel.serving.app as app_module

    assert app_module.start_scheduled_monitoring(threading.Event(), 0) is None


def test_without_postgres_the_process_leads_its_own_schedule(monkeypatch):
    import threading
    import time

    import ml_sentinel.serving.app as app_module

    monkeypatch.setattr(app_module, "DATABASE_URL", "")
    calls = []
    monkeypatch.setattr(app_module, "evaluate_monitoring", lambda **k: calls.append(k))
    stop = threading.Event()
    worker = app_module.start_scheduled_monitoring(stop, 0.02)
    deadline = time.monotonic() + 5
    while not calls and time.monotonic() < deadline:
        time.sleep(0.01)
    assert 'ml_sentinel_monitoring_scheduler_leader 1.0' in generate_latest().decode()
    stop.set()
    worker.join(timeout=5)

    assert calls and calls[0] == {"scheduled": True}
    assert 'ml_sentinel_monitoring_scheduler_leader 0.0' in generate_latest().decode()


def test_app_lifespan_runs_scheduled_monitoring(client, monkeypatch):
    import time

    import ml_sentinel.serving.app as app_module

    calls = []
    monkeypatch.setattr(app_module, "MONITORING_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(
        app_module,
        "evaluate_monitoring",
        lambda **kwargs: calls.append(kwargs),
    )

    with TestClient(app_module.app):
        deadline = time.monotonic() + 5
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)

    calls_at_shutdown = len(calls)
    time.sleep(0.2)

    assert calls_at_shutdown >= 2
    assert all(call == {"scheduled": True} for call in calls)
    assert len(calls) == calls_at_shutdown
    assert not any(
        thread.name == "ml-sentinel-monitoring" and thread.is_alive()
        for thread in __import__("threading").enumerate()
    )


@pytest.fixture
def scheduled_audit_service(client, tmp_path, monkeypatch):
    """Serve 30 healthy labeled predictions with an isolated audit log."""

    import time

    import ml_sentinel.serving.app as app_module

    class ConstantModel:
        def predict(self, features):
            return np.zeros(len(features), dtype=int)

    reference = pd.DataFrame(
        {
            "temperature": np.linspace(48, 52, 200),
            "pressure": np.linspace(96, 104, 200),
            "vibration": np.linspace(0.45, 0.55, 200),
            "load": np.linspace(45, 55, 200),
        }
    )
    reference_path = tmp_path / "reference.csv"
    reference.to_csv(reference_path, index=False)
    decision_log_path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(app_module, "REFERENCE_DATA_PATH", reference_path)
    monkeypatch.setattr(app_module, "MODEL", ConstantModel())
    monkeypatch.setattr(
        app_module,
        "MONITORING_DB_PATH",
        tmp_path / "observations.sqlite3",
    )
    monkeypatch.setattr(app_module, "DECISION_LOG_PATH", decision_log_path)
    monkeypatch.setattr(app_module, "_last_scheduled_audit", None)
    monkeypatch.setattr(
        app_module,
        "MODEL_CREATED_AT_MS",
        int((time.time() - 45 * 86_400) * 1000),
    )

    sample = reference.iloc[np.linspace(0, len(reference) - 1, 30).astype(int)]
    for row in sample.itertuples(index=False):
        response = client.post(
            "/predict",
            json={
                "temperature": row.temperature,
                "pressure": row.pressure,
                "vibration": row.vibration,
                "load": row.load,
                "actual_target": 0,
            },
        )
        assert response.status_code == 200

    def recorded_events():
        import json

        if not decision_log_path.exists():
            return []
        return [
            json.loads(line)
            for line in decision_log_path.read_text().splitlines()
        ]

    def recorded_reasons():
        return [event["policy_reason"] for event in recorded_events()]

    return app_module, recorded_reasons, recorded_events


def test_scheduled_audit_records_only_changed_decisions(
    scheduled_audit_service,
    monkeypatch,
):
    import time

    app_module, recorded_reasons, recorded_events = scheduled_audit_service

    for _ in range(3):
        app_module.evaluate_monitoring(scheduled=True)
    assert recorded_reasons() == ["model_age_above_threshold"]

    monkeypatch.setattr(
        app_module,
        "MODEL_CREATED_AT_MS",
        int((time.time() - 5 * 86_400) * 1000),
    )
    for _ in range(2):
        app_module.evaluate_monitoring(scheduled=True)

    assert recorded_reasons() == [
        "model_age_above_threshold",
        "no_reliability_threshold_breached",
    ]


def test_scheduled_audit_repeats_unchanged_decision_after_heartbeat(
    scheduled_audit_service,
    monkeypatch,
):
    import time

    app_module, recorded_reasons, recorded_events = scheduled_audit_service

    app_module.evaluate_monitoring(scheduled=True)
    key, _ = app_module._last_scheduled_audit
    monkeypatch.setattr(
        app_module,
        "_last_scheduled_audit",
        (key, time.monotonic() - app_module.MONITORING_AUDIT_HEARTBEAT_SECONDS),
    )
    app_module.evaluate_monitoring(scheduled=True)

    assert recorded_reasons() == ["model_age_above_threshold"] * 2


def test_zero_heartbeat_records_every_scheduled_decision(
    scheduled_audit_service,
    monkeypatch,
):
    app_module, recorded_reasons, recorded_events = scheduled_audit_service
    monkeypatch.setattr(app_module, "MONITORING_AUDIT_HEARTBEAT_SECONDS", 0.0)

    for _ in range(3):
        app_module.evaluate_monitoring(scheduled=True)

    assert len(recorded_reasons()) == 3


def test_requested_monitoring_is_always_audited(
    client,
    scheduled_audit_service,
):
    app_module, recorded_reasons, recorded_events = scheduled_audit_service

    app_module.evaluate_monitoring(scheduled=True)
    for _ in range(2):
        assert client.get("/monitoring/drift").status_code == 200

    assert len(recorded_reasons()) == 3
    assert [event["trigger"] for event in recorded_events()] == [
        "scheduled",
        "request",
        "request",
    ]


class _ConstantPredictor:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(len(features), self.value, dtype=int)


class _FailingPredictor:
    def predict(self, features):
        raise RuntimeError("candidate is broken")


@pytest.fixture
def shadow_service(client, tmp_path, monkeypatch):
    """Serve a production model that always predicts 0, with a fresh store."""

    import ml_sentinel.serving.app as app_module

    monkeypatch.setattr(app_module, "MODEL", _ConstantPredictor(0))
    monkeypatch.setattr(
        app_module,
        "MONITORING_DB_PATH",
        tmp_path / "observations.sqlite3",
    )
    monkeypatch.setattr(
        app_module,
        "DECISION_LOG_PATH",
        tmp_path / "decisions.jsonl",
    )
    reference_path = tmp_path / "reference.csv"
    pd.DataFrame(
        {
            "temperature": np.linspace(48, 52, 200),
            "pressure": np.linspace(96, 104, 200),
            "vibration": np.linspace(0.45, 0.55, 200),
            "load": np.linspace(45, 55, 200),
        }
    ).to_csv(reference_path, index=False)
    monkeypatch.setattr(app_module, "REFERENCE_DATA_PATH", reference_path)

    monkeypatch.setattr(app_module, "_blocked_candidate_version", None)
    monkeypatch.setattr(app_module, "CANARY_TRAFFIC_PERCENT_SETTING", 0.0)

    def use_candidate(model, version):
        monkeypatch.setattr(app_module, "CANDIDATE_MODEL", model)
        monkeypatch.setattr(app_module, "CANDIDATE_VERSION", version)

    def serve_labeled(count=30, full=False):
        bodies = []
        for index in range(count):
            response = client.post(
                "/predict",
                json={
                    "temperature": 48 + 4 * index / count,
                    "pressure": 96 + 8 * index / count,
                    "vibration": 0.45 + 0.1 * index / count,
                    "load": 45 + 10 * index / count,
                    "actual_target": 0,
                },
            )
            assert response.status_code == 200
            bodies.append(response.json())
        if full:
            return bodies
        return [body["prediction"] for body in bodies]

    return use_candidate, serve_labeled


def test_shadow_canary_blocks_worse_candidate(client, shadow_service):
    use_candidate, serve_labeled = shadow_service
    use_candidate(_ConstantPredictor(1), "99")

    predictions = serve_labeled()
    shadow = client.get("/monitoring/drift").json()["shadow_canary"]

    assert set(predictions) == {0}  # responses still come from production
    assert shadow == {
        "candidate_version": "99",
        "labeled_count": 30,
        "production_accuracy": 1.0,
        "candidate_accuracy": 0.0,
        "threshold": 0.02,
        "decision": "BLOCK",
    }


def test_shadow_canary_promotes_equal_candidate(client, shadow_service):
    use_candidate, serve_labeled = shadow_service
    use_candidate(_ConstantPredictor(0), "99")

    serve_labeled()
    shadow = client.get("/monitoring/drift").json()["shadow_canary"]

    assert shadow["decision"] == "PROMOTE"
    assert shadow["candidate_accuracy"] == 1.0


def test_shadow_canary_needs_enough_labeled_requests(client, shadow_service):
    use_candidate, serve_labeled = shadow_service
    use_candidate(_ConstantPredictor(1), "99")

    serve_labeled(count=10)
    shadow = client.get("/monitoring/drift").json()["shadow_canary"]

    assert shadow["labeled_count"] == 10
    assert shadow["decision"] == "INSUFFICIENT_DATA"


def test_failing_candidate_does_not_affect_serving(client, shadow_service):
    use_candidate, serve_labeled = shadow_service
    use_candidate(_FailingPredictor(), "99")

    predictions = serve_labeled()
    shadow = client.get("/monitoring/drift").json()["shadow_canary"]

    assert set(predictions) == {0}
    assert shadow["labeled_count"] == 0
    assert shadow["decision"] == "INSUFFICIENT_DATA"


def test_no_candidate_means_no_shadow_canary(client, shadow_service):
    use_candidate, serve_labeled = shadow_service
    use_candidate(None, None)

    serve_labeled()

    assert client.get("/monitoring/drift").json()["shadow_canary"] is None


def test_service_follows_candidate_alias(
    client,
    isolated_serving_model,
    monkeypatch,
):
    app_module, registry = isolated_serving_model
    monkeypatch.setattr(app_module, "CANDIDATE_MODEL", None)
    monkeypatch.setattr(app_module, "CANDIDATE_VERSION", None)
    candidate = _register_production_candidate(registry)

    registry.set_registered_model_alias(
        name="ml-sentinel-model",
        alias="candidate",
        version=candidate.version,
    )
    try:
        app_module.refresh_model_if_alias_changed()
        assert app_module.CANDIDATE_VERSION == str(candidate.version)
        assert app_module.CANDIDATE_MODEL is not None
    finally:
        registry.delete_registered_model_alias(
            name="ml-sentinel-model",
            alias="candidate",
        )

    app_module.refresh_model_if_alias_changed()
    assert app_module.CANDIDATE_VERSION is None
    assert app_module.CANDIDATE_MODEL is None



def _metric_values(metrics_text, name):
    values = {}
    for line in metrics_text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            key, value = line.rsplit(" ", maxsplit=1)
            values[key] = float(value)
    return values


def test_shadow_canary_metrics_report_blocked_candidate(client, shadow_service):
    use_candidate, serve_labeled = shadow_service
    use_candidate(_ConstantPredictor(1), "99")
    serve_labeled()

    client.get("/monitoring/drift")
    metrics_text = client.get("/metrics").text

    assert _metric_values(metrics_text, "ml_sentinel_shadow_canary_active") == {
        "ml_sentinel_shadow_canary_active": 1.0
    }
    assert _metric_values(
        metrics_text,
        "ml_sentinel_shadow_canary_labeled_count",
    ) == {"ml_sentinel_shadow_canary_labeled_count": 30.0}
    assert _metric_values(metrics_text, "ml_sentinel_shadow_canary_accuracy") == {
        'ml_sentinel_shadow_canary_accuracy{model="production"}': 1.0,
        'ml_sentinel_shadow_canary_accuracy{model="candidate"}': 0.0,
    }
    assert _metric_values(metrics_text, "ml_sentinel_shadow_canary_blocked") == {
        "ml_sentinel_shadow_canary_blocked": 1.0
    }


def test_shadow_canary_metrics_report_promoted_candidate(
    client,
    shadow_service,
):
    use_candidate, serve_labeled = shadow_service
    use_candidate(_ConstantPredictor(0), "99")
    serve_labeled()

    client.get("/monitoring/drift")
    metrics_text = client.get("/metrics").text

    assert _metric_values(metrics_text, "ml_sentinel_shadow_canary_blocked") == {
        "ml_sentinel_shadow_canary_blocked": 0.0
    }


def test_shadow_canary_metrics_without_candidate(client, shadow_service):
    import math

    use_candidate, serve_labeled = shadow_service
    use_candidate(None, None)
    serve_labeled(count=5)

    client.get("/monitoring/drift")
    metrics_text = client.get("/metrics").text

    assert _metric_values(metrics_text, "ml_sentinel_shadow_canary_active") == {
        "ml_sentinel_shadow_canary_active": 0.0
    }
    blocked = _metric_values(metrics_text, "ml_sentinel_shadow_canary_blocked")
    assert math.isnan(blocked["ml_sentinel_shadow_canary_blocked"])


@pytest.fixture
def canary_traffic(shadow_service, monkeypatch):
    """Split traffic with a fixed random sequence for repeatable routing."""

    import random

    import ml_sentinel.serving.app as app_module

    def set_percent(percent):
        monkeypatch.setattr(
            app_module, "CANARY_TRAFFIC_PERCENT_SETTING", float(percent)
        )

    monkeypatch.setattr(app_module, "_traffic_random", random.Random(42))
    use_candidate, serve_labeled = shadow_service
    return set_percent, use_candidate, serve_labeled


def test_canary_traffic_split_serves_configured_share(client, canary_traffic):
    set_percent, use_candidate, serve_labeled = canary_traffic
    set_percent(25)
    use_candidate(_ConstantPredictor(0), "99")

    responses = serve_labeled(200, full=True)
    served = [body["served_by"] for body in responses]

    assert 30 <= served.count("candidate") <= 70
    for body in responses:
        expected = "99" if body["served_by"] == "candidate" else "1"
        assert body["model_version"] == expected
    health = client.get("/health").json()
    assert health["candidate_version"] == "99"
    assert health["canary_traffic_percent"] == 25.0
    assert health["canary_traffic_active"] is True


def test_zero_canary_traffic_keeps_candidate_in_shadow(client, canary_traffic):
    set_percent, use_candidate, serve_labeled = canary_traffic
    set_percent(0)
    use_candidate(_ConstantPredictor(1), "99")

    responses = serve_labeled(50, full=True)

    assert {body["served_by"] for body in responses} == {"production"}
    assert {body["prediction"] for body in responses} == {0}
    assert client.get("/health").json()["canary_traffic_active"] is False


def test_blocked_candidate_stops_serving_traffic(client, canary_traffic):
    import ml_sentinel.serving.app as app_module

    set_percent, use_candidate, serve_labeled = canary_traffic
    set_percent(100)
    use_candidate(_ConstantPredictor(1), "99")

    first = serve_labeled(30, full=True)
    monitoring = client.get("/monitoring/drift").json()
    after_block = serve_labeled(10, full=True)

    assert {body["served_by"] for body in first} == {"candidate"}
    # The candidate's requests still count toward the comparison, with
    # production scored in the shadow, but not toward production quality.
    assert monitoring["shadow_canary"]["labeled_count"] == 30
    assert monitoring["shadow_canary"]["production_accuracy"] == 1.0
    assert monitoring["shadow_canary"]["candidate_accuracy"] == 0.0
    assert monitoring["shadow_canary"]["decision"] == "BLOCK"
    assert monitoring["observation_count"] == 30
    assert monitoring["quality_observation_count"] == 0
    assert {body["served_by"] for body in after_block} == {"production"}
    assert {body["prediction"] for body in after_block} == {0}
    assert client.get("/health").json()["canary_traffic_active"] is False
    assert app_module.CANARY_TRAFFIC_ACTIVE._value.get() == 0

    # A new candidate version is not held back by the old block.
    use_candidate(_ConstantPredictor(0), "100")
    resumed = serve_labeled(5, full=True)
    assert {body["served_by"] for body in resumed} == {"candidate"}


def test_failing_candidate_falls_back_to_production(client, canary_traffic):
    import ml_sentinel.serving.app as app_module

    set_percent, use_candidate, serve_labeled = canary_traffic
    set_percent(100)
    use_candidate(_FailingPredictor(), "99")
    fallbacks_before = app_module.CANARY_FALLBACK_COUNT._value.get()

    responses = serve_labeled(5, full=True)

    assert {body["served_by"] for body in responses} == {"production"}
    assert {body["model_version"] for body in responses} == {"1"}
    assert {body["prediction"] for body in responses} == {0}
    assert app_module.CANARY_FALLBACK_COUNT._value.get() == fallbacks_before + 5


def test_canary_traffic_percent_must_be_a_percentage(monkeypatch):
    import ml_sentinel.serving.app as app_module

    monkeypatch.setenv("CANARY_TRAFFIC_PERCENT", "150")
    with pytest.raises(ValueError, match="between 0 and 100"):
        app_module._canary_traffic_percent()

    monkeypatch.setenv("CANARY_TRAFFIC_PERCENT", "10")
    assert app_module._canary_traffic_percent() == 10.0


def test_api_executor_is_dry_run_unless_real_actions_are_allowed():
    import ml_sentinel.serving.app as app_module

    def no_cluster():
        raise AssertionError("a dry-run API must not connect to Kubernetes")

    for setting in ("", " , "):
        executor = app_module.build_action_executor(setting, connect=no_cluster)
        assert executor.dry_run is True
    assert app_module.ACTION_EXECUTOR.dry_run is True


def test_api_accepts_only_cluster_actions():
    import ml_sentinel.serving.app as app_module

    def no_cluster():
        raise AssertionError("invalid settings must fail before connecting")

    for setting in ("KEEP", "ROLLBACK,KEEP", "rollbak"):
        with pytest.raises(ValueError, match="ALLOWED_REAL_ACTIONS accepts only"):
            app_module.build_action_executor(setting, connect=no_cluster)


def test_api_real_actions_need_a_kubernetes_pod(monkeypatch):
    import ml_sentinel.serving.app as app_module
    from ml_sentinel.control.kubernetes import KubernetesError

    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)

    with pytest.raises(KubernetesError, match="Not running in a Kubernetes pod"):
        app_module.build_action_executor("BLOCK_DEPLOYMENT")


def test_api_runs_an_approved_rollback_on_its_deployment(
    scheduled_audit_service,
    monkeypatch,
):
    import ml_sentinel.control.actions as actions_module
    from ml_sentinel.control.kubernetes import KubernetesConnection
    from ml_sentinel.policy.engine import PolicyAction

    from .test_kubernetes_adapter import SERVER, FakeKubernetesApi

    app_module, _, recorded_events = scheduled_audit_service

    def no_registry(*_args, **_kwargs):
        raise AssertionError("the API must not move the MLflow alias")

    monkeypatch.setattr(actions_module, "promote_model", no_registry)
    # High latency makes the policy ask for a rollback.
    monkeypatch.setattr(
        app_module, "load_recent_latency", lambda *_args, **_kwargs: (900.0, 1200.0)
    )
    api = FakeKubernetesApi()
    executor = app_module.build_action_executor(
        " rollback ",
        connect=lambda: KubernetesConnection(server=SERVER, token="t"),
    )
    executor.executor.deployment_platform._session = api
    assert executor.policy.allowed_actions == {PolicyAction.ROLLBACK}
    assert executor.executor.rollback_target == "deployment"
    monkeypatch.setattr(app_module, "ACTION_EXECUTOR", executor)

    app_module.evaluate_monitoring(scheduled=True)
    (event,) = recorded_events()
    assert event["action"] == "ROLLBACK"
    assert event["status"] == "SUPPRESSED"
    assert event["guard"] == "pending_approval"
    assert api.calls == []

    executor.approvals.approve(event["approval_id"], decided_by="operator")
    # The decision is unchanged, but an action that ran is always audited.
    app_module.evaluate_monitoring(scheduled=True)
    events = recorded_events()
    assert len(events) == 2
    assert events[1]["status"] == "COMPLETED"
    assert events[1]["approval_id"] == event["approval_id"]
    assert "from revision 2 to revision 1" in events[1]["message"]
    image = api.deployment["spec"]["template"]["spec"]["containers"][0]["image"]
    assert image == "ml-sentinel:1"

    # The cooldown suppresses the next attempt, and the unchanged decision
    # is not recorded again before the heartbeat.
    patches = sum(call["method"] == "PATCH" for call in api.calls)
    app_module.evaluate_monitoring(scheduled=True)
    assert len(recorded_events()) == 2
    assert sum(call["method"] == "PATCH" for call in api.calls) == patches


def test_api_starts_a_retraining_job_only_when_retrain_is_allowed(
    scheduled_audit_service,
    monkeypatch,
):
    import ml_sentinel.control.actions as actions_module
    from ml_sentinel.control.kubernetes import KubernetesConnection
    from ml_sentinel.policy.engine import PolicyAction

    from .test_kubernetes_adapter import SERVER, FakeKubernetesApi

    app_module, _, recorded_events = scheduled_audit_service

    def connect():
        return KubernetesConnection(server=SERVER, token="t")

    without_retrain = app_module.build_action_executor("ROLLBACK", connect=connect)
    assert without_retrain.executor.retrain_launcher is None

    def no_local_training(*_args, **_kwargs):
        raise AssertionError("the API must not train or move an MLflow alias")

    monkeypatch.setattr(actions_module, "retrain_and_validate", no_local_training)
    monkeypatch.setattr(actions_module, "promote_model", no_local_training)
    api = FakeKubernetesApi()
    executor = app_module.build_action_executor("retrain", connect=connect)
    executor.executor.deployment_platform._session = api
    assert executor.policy.allowed_actions == {PolicyAction.RETRAIN}
    assert executor.executor.retrain_launcher.adapter is executor.executor.deployment_platform
    monkeypatch.setattr(app_module, "ACTION_EXECUTOR", executor)

    import ml_sentinel.control.controller as controller_module

    # Make the policy ask for retraining, as low model quality would.
    def retrain(_signals):
        return PolicyAction.RETRAIN, "model_quality_below_threshold"

    monkeypatch.setattr(app_module, "evaluate_policy_with_reason", retrain)
    monkeypatch.setattr(controller_module, "evaluate_policy_with_reason", retrain)
    app_module.evaluate_monitoring(scheduled=True)
    (event,) = recorded_events()
    assert event["action"] == "RETRAIN"
    assert event["guard"] == "pending_approval"
    assert api.jobs == []

    executor.approvals.approve(event["approval_id"], decided_by="operator")
    app_module.evaluate_monitoring(scheduled=True)
    events = recorded_events()
    assert events[-1]["status"] == "STARTED"
    assert events[-1]["approval_id"] == event["approval_id"]
    (job,) = api.jobs
    assert job["metadata"]["name"] in events[-1]["message"]
    assert job["spec"]["template"]["spec"]["containers"][0]["command"][2] == (
        "ml_sentinel.models.retrain_candidate"
    )


APPROVAL_TEST_TOKEN = "test-approval-token-0123456789"


def pending_approval_metric(client, action):
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(f'ml_sentinel_pending_approvals{{action="{action}"}}'):
            return float(line.split()[-1])
    return None


def test_approval_endpoints_are_disabled_without_a_token(client, monkeypatch):
    import ml_sentinel.serving.app as app_module

    monkeypatch.setattr(app_module, "APPROVAL_TOKEN", None)

    response = client.get(
        "/approvals", headers={"Authorization": f"Bearer {APPROVAL_TEST_TOKEN}"}
    )
    assert response.status_code == 403
    assert "APPROVAL_TOKEN" in response.json()["detail"]


def test_approval_endpoints_require_the_token(client, monkeypatch):
    import ml_sentinel.serving.app as app_module

    monkeypatch.setattr(app_module, "APPROVAL_TOKEN", APPROVAL_TEST_TOKEN)

    for headers in (
        {},
        {"Authorization": "Bearer wrong-token-0123456789"},
        {"Authorization": APPROVAL_TEST_TOKEN},
        {"Authorization": f"Basic {APPROVAL_TEST_TOKEN}"},
    ):
        response = client.get("/approvals", headers=headers)
        assert response.status_code == 401, headers
        assert response.headers["WWW-Authenticate"] == "Bearer"
    response = client.post("/approvals/abc/approve", json={"by": "x"})
    assert response.status_code == 401


def test_approval_token_must_be_long_enough():
    import ml_sentinel.serving.app as app_module

    assert app_module._approval_token("  ") is None
    assert app_module._approval_token(f" {APPROVAL_TEST_TOKEN} ") == APPROVAL_TEST_TOKEN
    with pytest.raises(ValueError, match="at least 16 characters"):
        app_module._approval_token("short-token")


@pytest.mark.parametrize("backend", ["files", "postgres"])
def test_approvals_can_be_decided_through_the_api(
    client, monkeypatch, request, backend
):
    import ml_sentinel.serving.app as app_module
    from ml_sentinel.control.approvals import ApprovalStore as FileOrUrlStore

    # With DATABASE_URL, the endpoints and every replica's guard share
    # approval requests in Postgres.
    location = None
    if backend == "postgres":
        location = request.getfixturevalue("postgres_url")
        monkeypatch.setattr(app_module, "DATABASE_URL", location)

    def ApprovalStore():
        return FileOrUrlStore(location)

    monkeypatch.setattr(app_module, "APPROVAL_TOKEN", APPROVAL_TEST_TOKEN)
    auth = {"Authorization": f"Bearer {APPROVAL_TEST_TOKEN}"}
    assert pending_approval_metric(client, "ROLLBACK") == 0

    rollback = ApprovalStore().request("ROLLBACK")
    block = ApprovalStore().request("BLOCK_DEPLOYMENT")
    assert pending_approval_metric(client, "ROLLBACK") == 1
    assert pending_approval_metric(client, "BLOCK_DEPLOYMENT") == 1

    listed = client.get("/approvals", headers=auth).json()["requests"]
    assert {record["id"] for record in listed} == {rollback["id"], block["id"]}

    response = client.post(
        f"/approvals/{rollback['id']}/approve", headers=auth, json={"by": " operator "}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "approved"
    assert response.json()["decided_by"] == "operator"
    assert pending_approval_metric(client, "ROLLBACK") == 0

    response = client.post(
        f"/approvals/{block['id']}/reject", headers=auth, json={"by": "operator"}
    )
    assert response.json()["status"] == "rejected"
    assert pending_approval_metric(client, "BLOCK_DEPLOYMENT") == 0

    again = client.post(
        f"/approvals/{rollback['id']}/approve", headers=auth, json={"by": "operator"}
    )
    assert again.status_code == 409
    missing = client.post("/approvals/missing/approve", headers=auth, json={"by": "x"})
    assert missing.status_code == 404
    unnamed = client.post(
        f"/approvals/{block['id']}/approve", headers=auth, json={"by": ""}
    )
    assert unnamed.status_code == 422
    # The guard uses the API's approval exactly as one made on the command line.
    assert ApprovalStore().take_approved("ROLLBACK")["id"] == rollback["id"]


def test_chaos_prediction_delay_is_validated():
    import ml_sentinel.serving.app as app_module

    assert app_module._chaos_prediction_delay_ms("") == 0
    assert app_module._chaos_prediction_delay_ms("800") == 800
    for value in ("-1", "10001"):
        with pytest.raises(ValueError, match="CHAOS_PREDICTION_DELAY_MS"):
            app_module._chaos_prediction_delay_ms(value)
    assert app_module.CHAOS_PREDICTION_DELAY_MS == 0


def test_chaos_prediction_delay_counts_as_serving_latency(client, tmp_path, monkeypatch):
    import ml_sentinel.serving.app as app_module
    from ml_sentinel.monitoring.observations import load_recent_latency

    database = tmp_path / "observations.sqlite3"
    monkeypatch.setattr(app_module, "MONITORING_DB_PATH", database)
    monkeypatch.setattr(app_module, "CHAOS_PREDICTION_DELAY_MS", 40.0)

    response = client.post(
        "/predict",
        json={"temperature": 50.0, "pressure": 100.0, "vibration": 0.5, "load": 50.0},
    )

    assert response.status_code == 200
    average, _ = load_recent_latency(database, response.json()["model_version"])
    assert average >= 40.0


def test_canary_demo_traffic_blocks_bad_candidate_and_pauses_split(
    client, shadow_service, monkeypatch
):
    """The canary demo's traffic fills the comparison end to end."""

    import ml_sentinel.serving.app as app_module
    from ml_sentinel.chaos.canary_demo import canary_report, send_traffic
    from ml_sentinel.chaos.runner import build_bad_candidate
    from ml_sentinel.data.generator import DataScenario, generate_data
    from ml_sentinel.models.training import train_model

    train_data = generate_data(
        n_samples=2000, scenario=DataScenario.NORMAL, seed=7
    )
    monkeypatch.setattr(app_module, "MODEL", train_model(train_data))
    use_candidate, _ = shadow_service
    use_candidate(build_bad_candidate(train_data), "99")
    monkeypatch.setattr(app_module, "CANARY_TRAFFIC_PERCENT_SETTING", 50.0)

    served = send_traffic(
        "http://testserver", 80, seed=11, session=client, timeout=None
    )
    report = canary_report("http://testserver", session=client, timeout=None)

    assert {served_by for served_by, _ in served} == {"production", "candidate"}
    assert report["candidate_version"] == "99"
    assert report["labeled_count"] == 80
    assert report["decision"] == "BLOCK"
    assert report["candidate_accuracy"] < report["production_accuracy"]

    # Once blocked, the split pauses and production serves every request.
    after_block = send_traffic(
        "http://testserver", 20, seed=12, session=client, timeout=None
    )
    assert {served_by for served_by, _ in after_block} == {"production"}


# Replicas sharing state through Postgres. These use the client fixture so
# the API loads the test registry before they import it.
def test_replicas_share_one_monitoring_schedule(client, postgres_url, monkeypatch):
    import threading
    import time

    import ml_sentinel.serving.app as app_module

    monkeypatch.setattr(app_module, "DATABASE_URL", postgres_url)
    evaluating_threads = []
    monkeypatch.setattr(
        app_module,
        "evaluate_monitoring",
        lambda **kwargs: evaluating_threads.append(threading.get_ident()),
    )

    def wait_for(condition):
        deadline = time.monotonic() + 10
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert condition()

    stops = [threading.Event(), threading.Event()]
    workers = [app_module.start_scheduled_monitoring(stop, 0.02) for stop in stops]
    try:
        wait_for(lambda: len(evaluating_threads) >= 10)
        assert len(set(evaluating_threads)) == 1
        leader_index = [worker.ident for worker in workers].index(
            evaluating_threads[0]
        )

        # The leader stops; the other replica takes over the schedule.
        stops[leader_index].set()
        workers[leader_index].join(timeout=5)
        standby = workers[1 - leader_index].ident
        wait_for(lambda: standby in evaluating_threads)
    finally:
        for stop, worker in zip(stops, workers):
            stop.set()
            worker.join(timeout=5)


def _shadow_block(version):
    from ml_sentinel.serving.app import ShadowCanaryResponse

    return ShadowCanaryResponse(
        candidate_version=version,
        labeled_count=40,
        production_accuracy=0.9,
        candidate_accuracy=0.4,
        threshold=0.02,
        decision="BLOCK",
    )


@pytest.fixture
def canary_replica(client, postgres_url, monkeypatch):
    """The API's canary state on a shared database, resettable to act as
    another replica that has not seen the comparison."""

    import ml_sentinel.serving.app as app_module

    monkeypatch.setattr(app_module, "DATABASE_URL", postgres_url)
    monkeypatch.setattr(app_module, "CANARY_TRAFFIC_PERCENT_SETTING", 50.0)
    monkeypatch.setattr(app_module, "_blocked_candidate_version", None)
    monkeypatch.setattr(app_module, "_canary_state_checked_at", None)
    monkeypatch.setattr(app_module, "_canary_state_readable", True)

    def as_another_replica():
        app_module._blocked_candidate_version = None
        app_module._canary_state_checked_at = None

    return app_module, as_another_replica


def test_a_canary_block_reaches_replicas_that_did_not_compare(canary_replica):
    from ml_sentinel.storage import locked_document

    app_module, as_another_replica = canary_replica

    app_module.update_canary_traffic("9", _shadow_block("9"))
    as_another_replica()

    assert app_module.canary_traffic_active("9") is False
    assert app_module.canary_traffic_active("10") is True

    with locked_document(app_module.DATABASE_URL, "canary_traffic") as state:
        state["blocked_candidate_version"] = None
    as_another_replica()
    assert app_module.canary_traffic_active("9") is True


def test_shared_canary_state_is_read_at_most_every_few_seconds(
    canary_replica, monkeypatch
):
    app_module, as_another_replica = canary_replica
    reads = []
    real_read = app_module.read_document

    def counting_read(*args):
        reads.append(args)
        return real_read(*args)

    monkeypatch.setattr(app_module, "read_document", counting_read)
    as_another_replica()

    for _ in range(50):
        app_module.canary_traffic_active("9")

    assert len(reads) == 1


def test_unreadable_canary_state_pauses_the_split(canary_replica, monkeypatch):
    app_module, as_another_replica = canary_replica

    def failing_read(*args):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(app_module, "read_document", failing_read)
    as_another_replica()

    assert app_module.canary_traffic_active("9") is False
    assert app_module.route_to_candidate("9") is False
