"""Validation must not prefer a model that predicts one class for everything.

Production version 4 once predicted class 1 for every request. Its logged
F1 (measured on its own, mostly class-1 validation data) beat a far better
retrained model, so automatic retraining would have refused the fix.
"""

import mlflow
import mlflow.sklearn
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from ml_sentinel.control.self_healing import retrain_and_validate
from ml_sentinel.data.generator import DataScenario, generate_data
from ml_sentinel.data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from ml_sentinel.models.training import train_model
from ml_sentinel.models.validation import validate_on_dataset
from ml_sentinel.registry.model_registry import MODEL_NAME, promote_model


@pytest.fixture
def isolated_registry(tmp_path, monkeypatch):
    """Point every MLflow call, including training, at a temporary store."""

    # Model artifacts and training output are written relative to the
    # working directory; keep them out of the repository.
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("shared-data-validation")
    yield tmp_path
    mlflow.set_tracking_uri("sqlite:///mlflow.db")


def register(model):
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(model, name="model")
    return str(
        mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME).version
    )


def always_class_one(data):
    return DummyClassifier(strategy="constant", constant=1).fit(
        data[FEATURE_COLUMNS], data[TARGET_COLUMN]
    )


def test_balanced_accuracy_rejects_a_constant_model(isolated_registry):
    training = generate_data(n_samples=2000, scenario=DataScenario.NORMAL, seed=1)
    evaluation = generate_data(n_samples=1000, scenario=DataScenario.NORMAL, seed=2)
    constant_version = register(always_class_one(training))
    trained_version = register(train_model(training))

    result = validate_on_dataset(trained_version, constant_version, evaluation)

    assert result.metric_name == "balanced_accuracy"
    assert result.current_metric == pytest.approx(0.5)
    assert result.candidate_metric > 0.55
    assert result.decision == "PROMOTE"

    # The same rows scored with F1 prefer the constant model, which is the
    # failure this default avoids.
    by_f1 = validate_on_dataset(
        trained_version, constant_version, evaluation, metric_name="f1"
    )
    assert by_f1.decision == "BLOCK"


def test_validation_blocks_a_constant_candidate(isolated_registry):
    training = generate_data(n_samples=2000, scenario=DataScenario.NORMAL, seed=3)
    evaluation = generate_data(n_samples=1000, scenario=DataScenario.NORMAL, seed=4)
    trained_version = register(train_model(training))
    constant_version = register(always_class_one(training))

    result = validate_on_dataset(constant_version, trained_version, evaluation)

    assert result.decision == "BLOCK"


def test_validation_requires_evaluation_rows(isolated_registry):
    with pytest.raises(ValueError, match="non-empty"):
        validate_on_dataset(
            "2",
            "1",
            generate_data(n_samples=10, seed=5).iloc[0:0],
            load_model=lambda version: None,
        )


def test_retraining_replaces_a_constant_production_model(isolated_registry):
    data = generate_data(n_samples=1000, scenario=DataScenario.NORMAL, seed=6)
    positives = data[data[TARGET_COLUMN] == 1]
    negatives = data[data[TARGET_COLUMN] == 0].head(len(positives) // 9)
    imbalanced = pd.concat([positives, negatives])  # about 90% class 1, like v4's data
    production = register(always_class_one(imbalanced))
    promote_model(production)
    training_path = isolated_registry / "training.csv"
    generate_data(n_samples=1500, scenario=DataScenario.NORMAL, seed=7).to_csv(
        training_path, index=False
    )

    result = retrain_and_validate(
        training_data_path=training_path,
        model_output_path=isolated_registry / "model.joblib",
    )

    assert result.promotion.decision == "PROMOTE"
    assert result.promotion.validation.metric_name == "balanced_accuracy"
    assert result.promotion.validation.current_metric == pytest.approx(0.5)
    new_production = mlflow.MlflowClient().get_model_version_by_alias(
        MODEL_NAME, "production"
    )
    assert str(new_production.version) == result.promotion.candidate_version
