import mlflow
import pytest
from mlflow import MlflowClient

from ml_sentinel.chaos.canary_demo import (
    CanaryDemoError,
    clear_candidate,
    main,
    register_candidate,
    send_traffic,
)
from ml_sentinel.data.generator import DataScenario, generate_data
from ml_sentinel.data.schema import FEATURE_COLUMNS
from ml_sentinel.registry.model_registry import (
    CANARY_DEMO_TAG,
    MODEL_NAME,
    get_previous_version,
)


@pytest.fixture(scope="module")
def training_data(tmp_path_factory):
    """Labeled training data; the DVC-tracked reference file is not in git."""

    path = tmp_path_factory.mktemp("data") / "reference.csv"
    generate_data(n_samples=2000, scenario=DataScenario.NORMAL, seed=7).to_csv(
        path, index=False
    )
    return path


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """An isolated registry whose production alias points at version 1."""

    # Model artifacts are written relative to the working directory.
    monkeypatch.chdir(tmp_path)
    previous_uri = mlflow.get_tracking_uri()
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    client.create_registered_model(MODEL_NAME)
    production = client.create_model_version(MODEL_NAME, source="production-model")
    client.set_registered_model_alias(MODEL_NAME, "production", production.version)
    try:
        yield client
    finally:
        mlflow.set_tracking_uri(previous_uri)


def _alias(client, alias):
    return client.get_model_version_by_alias(MODEL_NAME, alias)


def test_bad_candidate_is_registered_tagged_and_leaves_production(registry, training_data):
    result = register_candidate("bad", training_data)

    candidate = _alias(registry, "candidate")
    assert str(candidate.version) == result["candidate_version"] == "2"
    assert candidate.tags[CANARY_DEMO_TAG] == "bad"
    assert str(_alias(registry, "production").version) == "1"
    assert result["production_version"] == "1"
    # Inverted labels make the bad candidate worse than chance.
    assert result["metrics"]["accuracy"] < 0.5


def test_healthy_candidate_scores_like_a_retrained_model(registry, training_data):
    result = register_candidate("healthy", training_data)

    assert result["metrics"]["accuracy"] > 0.5
    assert _alias(registry, "candidate").tags[CANARY_DEMO_TAG] == "healthy"


def test_demo_candidate_replaces_an_earlier_demo_candidate(registry, training_data):
    register_candidate("bad", training_data)
    register_candidate("healthy", training_data)

    assert str(_alias(registry, "candidate").version) == "3"
    assert str(_alias(registry, "production").version) == "1"


def test_register_requires_a_production_model(registry, training_data):
    registry.delete_registered_model_alias(MODEL_NAME, "production")

    with pytest.raises(CanaryDemoError, match="production alias"):
        register_candidate("bad", training_data)

    assert str(registry.search_model_versions(f"name='{MODEL_NAME}'")[0].version) == "1"


def test_register_rejects_unknown_kind(registry, training_data):
    with pytest.raises(ValueError, match="healthy, bad"):
        register_candidate("worse", training_data)


def test_demo_never_replaces_or_clears_a_real_candidate(registry, training_data):
    real = registry.create_model_version(MODEL_NAME, source="real-candidate")
    registry.set_registered_model_alias(MODEL_NAME, "candidate", real.version)

    with pytest.raises(CanaryDemoError, match="did not register"):
        register_candidate("bad", training_data)
    with pytest.raises(CanaryDemoError, match="leaving it in place"):
        clear_candidate()

    assert str(_alias(registry, "candidate").version) == str(real.version)


def test_clear_removes_only_the_alias(registry, training_data):
    version = register_candidate("bad", training_data)["candidate_version"]

    assert clear_candidate() == version
    assert clear_candidate() is None
    with pytest.raises(Exception):
        _alias(registry, "candidate")
    # The version stays registered, and production is untouched.
    assert registry.get_model_version(MODEL_NAME, version).tags[CANARY_DEMO_TAG] == "bad"
    assert str(_alias(registry, "production").version) == "1"


def test_rollback_never_selects_a_demo_version(registry, training_data):
    register_candidate("bad", training_data)  # version 2
    newer = registry.create_model_version(MODEL_NAME, source="retrained")  # 3
    registry.set_registered_model_alias(MODEL_NAME, "production", newer.version)

    assert str(get_previous_version().version) == "1"


def test_cli_register_and_clear_print_versions(registry, training_data, capsys):
    main(["register", "--kind", "bad", "--data", str(training_data)])
    assert "Registered bad candidate version 2" in capsys.readouterr().out

    main(["clear"])
    assert "Removed the candidate alias from demo version 2" in capsys.readouterr().out


class _FakeResponse:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self._body


class _FakeSession:
    def __init__(self):
        self.payloads = []

    def post(self, url, json, timeout=None):
        assert timeout == 10.0
        self.payloads.append((url, json))
        served_by = "candidate" if len(self.payloads) % 4 == 0 else "production"
        version = "8" if served_by == "candidate" else "7"
        return _FakeResponse(
            {"prediction": 0, "served_by": served_by, "model_version": version}
        )


def test_send_traffic_sends_labeled_rows_and_counts_who_served():
    session = _FakeSession()

    served = send_traffic("http://api:8000/", 20, seed=3, session=session)

    assert served == {("production", "7"): 15, ("candidate", "8"): 5}
    url, payload = session.payloads[0]
    assert url == "http://api:8000/predict"
    assert set(payload) == {*FEATURE_COLUMNS, "actual_target"}
    assert {p["actual_target"] for _, p in session.payloads} <= {0, 1}


def test_send_traffic_rejects_an_empty_run():
    with pytest.raises(ValueError, match="at least 1"):
        send_traffic(count=0, session=_FakeSession())
