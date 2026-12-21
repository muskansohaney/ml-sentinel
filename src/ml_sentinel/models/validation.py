from __future__ import annotations

from dataclasses import dataclass

import mlflow.sklearn
import pandas as pd

from ml_sentinel.models.evaluation import evaluate_model
from ml_sentinel.registry.model_registry import MODEL_NAME, get_model_metrics


# Balanced accuracy gives a model that predicts one class for everything
# 0.5, so it cannot win by matching the majority class. F1 and accuracy
# can both reward that on imbalanced data.
DEFAULT_VALIDATION_METRIC = "balanced_accuracy"


@dataclass(frozen=True)
class ValidationResult:
    """Result of comparing a candidate model with the active model."""

    decision: str
    candidate_metric: float
    current_metric: float | None
    metric_name: str


def validate_candidate(
    candidate_metric: float,
    current_metric: float | None,
    metric_name: str = "f1",
) -> ValidationResult:
    """
    Decide whether a candidate model is good enough for promotion.

    A candidate is accepted when:
    - there is no current model, or
    - the candidate metric is at least as good as the current metric.
    """

    if current_metric is None:
        decision = "PROMOTE"
    elif candidate_metric >= current_metric:
        decision = "PROMOTE"
    else:
        decision = "BLOCK"

    return ValidationResult(
        decision=decision,
        candidate_metric=candidate_metric,
        current_metric=current_metric,
        metric_name=metric_name,
    )


def validate_registered_models(
    candidate_version: str,
    current_version: str | None,
    metric_name: str = "f1",
) -> ValidationResult:
    """
    Validate a registered candidate model against the current model.

    Metrics are retrieved from MLflow for both model versions. Each version
    logged them on its own validation data, so the numbers are only
    comparable when both runs used the same data; prefer
    ``validate_on_dataset``.
    """

    candidate_metrics = get_model_metrics(candidate_version)

    if metric_name not in candidate_metrics:
        raise ValueError(
            f"Candidate model version {candidate_version} "
            f"does not contain metric '{metric_name}'."
        )

    candidate_metric = candidate_metrics[metric_name]

    if current_version is None:
        current_metric = None
    else:
        current_metrics = get_model_metrics(current_version)

        if metric_name not in current_metrics:
            raise ValueError(
                f"Current model version {current_version} "
                f"does not contain metric '{metric_name}'."
            )

        current_metric = current_metrics[metric_name]

    return validate_candidate(
        candidate_metric=candidate_metric,
        current_metric=current_metric,
        metric_name=metric_name,
    )

def load_registered_model(version: str):
    """Load a registered model version from MLflow."""

    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")


def validate_on_dataset(
    candidate_version: str,
    current_version: str | None,
    evaluation_data: pd.DataFrame,
    metric_name: str = DEFAULT_VALIDATION_METRIC,
    *,
    load_model=load_registered_model,
) -> ValidationResult:
    """Score the candidate and current models on the same labeled data.

    Unlike comparing logged metrics, both numbers come from the same rows,
    so a model cannot look better only because its own validation data
    was easier.
    """

    if evaluation_data.empty:
        raise ValueError("Validation requires non-empty evaluation data.")

    candidate_metric = evaluate_model(
        load_model(candidate_version),
        evaluation_data,
    )[metric_name]
    current_metric = (
        None
        if current_version is None
        else evaluate_model(load_model(current_version), evaluation_data)[
            metric_name
        ]
    )

    return validate_candidate(
        candidate_metric=float(candidate_metric),
        current_metric=None if current_metric is None else float(current_metric),
        metric_name=metric_name,
    )
