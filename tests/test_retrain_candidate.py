import json

import mlflow
import mlflow.sklearn
import pytest
from mlflow import MlflowClient

import ml_sentinel.models.retrain_candidate as retrain_module
from ml_sentinel.data.generator import DataScenario, generate_data
from ml_sentinel.data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from ml_sentinel.models.retrain_candidate import (
    RetrainError,
    main,
    retrain_candidate,
)
from ml_sentinel.models.training import train_model
from ml_sentinel.models.validation import ValidationResult
from ml_sentinel.monitoring.observations import record_prediction
from ml_sentinel.registry.model_registry import (
    CANARY_DEMO_TAG,
    MODEL_NAME,
    RETRAIN_JOB_TAG,
    get_previous_version,
)


@pytest.fixture(scope="module")
def reference_data(tmp_path_factory):
    """Labeled reference data; the DVC-tracked reference file is not in git."""

    path = tmp_path_factory.mktemp("data") / "reference.csv"
    generate_data(n_samples=1500, scenario=DataScenario.NORMAL, seed=7).to_csv(
        path, index=False
    )
    return path


def _log_model(model):
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(model, name="model")
    return mlflow.register_model(info.model_uri, MODEL_NAME)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """An isolated registry whose production model was trained on inverted
    labels, so a correctly retrained model always scores better."""

    # Model artifacts are written relative to the working directory.
    monkeypatch.chdir(tmp_path)
    previous_uri = mlflow.get_tracking_uri()
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    # MLflow keeps the active experiment of the previous registry.
    mlflow.set_experiment("ml-sentinel")
    client = MlflowClient()
    inverted = generate_data(n_samples=400, scenario=DataScenario.NORMAL, seed=3)
    inverted[TARGET_COLUMN] = 1 - inverted[TARGET_COLUMN]
    production = _log_model(train_model(inverted))
    client.set_registered_model_alias(MODEL_NAME, "production", production.version)
    try:
        yield client
    finally:
        mlflow.set_tracking_uri(previous_uri)


@pytest.fixture
def observations(tmp_path):
    """A SQLite observation store with 200 labeled and 30 unlabeled rows."""

    path = tmp_path / "monitoring.sqlite3"
    rows = generate_data(n_samples=230, scenario=DataScenario.NORMAL, seed=11)
    for index, row in rows.iterrows():
        record_prediction(
            path,
            {column: row[column] for column in FEATURE_COLUMNS},
            prediction=int(row[TARGET_COLUMN]),
            actual_target=int(row[TARGET_COLUMN]) if index < 200 else None,
            model_version="1",
        )
    return path


def _alias(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except Exception:
        return None


def test_better_model_becomes_the_candidate_and_production_stays(
    registry, reference_data, observations
):
    result = retrain_candidate(
        reason="feature_drift",
        reference_path=reference_data,
        observations=observations,
    )

    assert result["decision"] == "CANDIDATE"
    assert result["candidate_version"] == "2"
    assert result["production_version"] == "1"
    assert result["labeled_rows"] == 200
    # 80% of the recent rows train; the other 20% are only for validation.
    assert result["training_rows"] == 1500 + 160
    assert result["validation_rows"] == 40
    assert result["candidate_metric"] > result["production_metric"]
    candidate = _alias(registry, "candidate")
    assert str(candidate.version) == "2"
    assert candidate.tags[RETRAIN_JOB_TAG] == "accepted"
    assert candidate.tags["ml_sentinel.retrain_reason"] == "feature_drift"
    assert str(_alias(registry, "production").version) == "1"

    # A later run may replace a candidate that retraining registered.
    again = retrain_candidate(reference_path=reference_data, observations=observations)
    assert again["replaced_candidate"] == "2"
    assert str(_alias(registry, "candidate").version) == "3"
    assert str(_alias(registry, "production").version) == "1"


def test_worse_model_is_rejected_and_never_a_rollback_target(
    registry, reference_data, observations, monkeypatch
):
    monkeypatch.setattr(
        retrain_module,
        "validate_on_dataset",
        lambda **_kwargs: ValidationResult("BLOCK", 0.4, 0.8, "balanced_accuracy"),
    )

    result = retrain_candidate(reference_path=reference_data, observations=observations)

    assert result["decision"] == "REJECTED"
    assert _alias(registry, "candidate") is None
    rejected = registry.get_model_version(MODEL_NAME, result["candidate_version"])
    assert rejected.tags[RETRAIN_JOB_TAG] == "rejected"
    assert str(_alias(registry, "production").version) == "1"

    # If a person later promotes a newer version, rollback skips the
    # rejected one and returns to the earlier production model.
    newer = registry.create_model_version(MODEL_NAME, source="newer-model")
    registry.set_registered_model_alias(MODEL_NAME, "production", newer.version)
    assert str(get_previous_version().version) == "1"


def test_a_candidate_set_by_someone_else_is_left_alone(
    registry, reference_data, observations
):
    demo = registry.create_model_version(MODEL_NAME, source="demo-model")
    registry.set_model_version_tag(MODEL_NAME, demo.version, CANARY_DEMO_TAG, "bad")
    registry.set_registered_model_alias(MODEL_NAME, "candidate", demo.version)

    with pytest.raises(RetrainError, match="retraining did not register"):
        retrain_candidate(reference_path=reference_data, observations=observations)

    assert str(_alias(registry, "candidate").version) == str(demo.version)
    assert len(registry.search_model_versions(f"name='{MODEL_NAME}'")) == 2


def test_retraining_needs_enough_labeled_predictions(
    registry, reference_data, observations
):
    with pytest.raises(RetrainError, match="Only 200 recent predictions have a label"):
        retrain_candidate(
            reference_path=reference_data,
            observations=observations,
            min_labeled=201,
        )
    assert len(registry.search_model_versions(f"name='{MODEL_NAME}'")) == 1


def test_retraining_needs_a_production_model(registry, reference_data, observations):
    registry.delete_registered_model_alias(MODEL_NAME, "production")

    with pytest.raises(RetrainError, match="No production model"):
        retrain_candidate(reference_path=reference_data, observations=observations)


def test_cli_prints_the_result_and_fails_with_exit_code_one(
    registry, reference_data, observations, capsys
):
    main(["--reference", str(reference_data), "--observations", str(observations)])
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert result["decision"] == "CANDIDATE"

    with pytest.raises(SystemExit) as exit_info:
        main([
            "--reference", str(reference_data),
            "--observations", str(observations),
            "--min-labeled", "500",
        ])
    assert exit_info.value.code == 1
    failure = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert failure["decision"] == "FAILED"
    assert "needs at least 500" in failure["error"]


def test_both_models_are_scored_only_on_held_out_recent_rows(
    registry, reference_data, observations, monkeypatch
):
    import pandas as pd

    from ml_sentinel.monitoring.observations import load_labeled_observations

    scored, trained = [], []
    real_validate = retrain_module.validate_on_dataset
    real_train = retrain_module.train_and_register

    def recording_validate(**kwargs):
        scored.append(kwargs["evaluation_data"])
        return real_validate(**kwargs)

    def recording_train(data_path, **kwargs):
        trained.append(pd.read_csv(data_path))
        return real_train(data_path=data_path, **kwargs)

    monkeypatch.setattr(retrain_module, "validate_on_dataset", recording_validate)
    monkeypatch.setattr(retrain_module, "train_and_register", recording_train)

    retrain_candidate(reference_path=reference_data, observations=observations)

    (validation,) = scored
    (training,) = trained
    key = FEATURE_COLUMNS + [TARGET_COLUMN]
    recent = load_labeled_observations(observations)
    validation_rows = set(map(tuple, validation[key].round(6).values))
    assert len(validation) == 40
    assert validation_rows <= set(map(tuple, recent[key].round(6).values))
    assert not validation_rows & set(map(tuple, training[key].round(6).values))
    assert set(validation[TARGET_COLUMN]) == {0, 1}


def test_recent_labels_must_include_both_classes(registry, reference_data, tmp_path):
    path = tmp_path / "one-class.sqlite3"
    rows = generate_data(n_samples=200, scenario=DataScenario.NORMAL, seed=5)
    for _, row in rows.iterrows():
        record_prediction(
            path,
            {column: row[column] for column in FEATURE_COLUMNS},
            prediction=1,
            actual_target=1,
            model_version="1",
        )

    with pytest.raises(RetrainError, match="both classes"):
        retrain_candidate(reference_path=reference_data, observations=path)
