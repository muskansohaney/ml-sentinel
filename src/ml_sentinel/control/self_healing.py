from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_sentinel.control.promotion import (
    PromotionResult,
    validate_and_promote,
)
from ml_sentinel.data.loader import load_dataset
from ml_sentinel.models.train import split_dataset, train_and_register
from ml_sentinel.models.validation import DEFAULT_VALIDATION_METRIC
from ml_sentinel.registry.model_registry import (
    get_production_version,
)


@dataclass(frozen=True)
class SelfHealingResult:
    """Result of the automated retraining and promotion workflow."""

    training: dict[str, Any]
    promotion: PromotionResult


def retrain_and_validate(
    training_data_path: str | Path,
    model_output_path: str | Path = "models/model.joblib",
    metric_name: str = DEFAULT_VALIDATION_METRIC,
) -> SelfHealingResult:
    """
    Train a candidate model, compare it with the current model,
    and promote it only when validation approves it.

    Both models are scored on the validation rows the training run held
    out, so the candidate has not seen them.
    """

    current_version = get_production_version()

    training_result = train_and_register(
        data_path=training_data_path,
        output_path=model_output_path,
    )

    candidate_version = training_result["model_version"]
    _, validation_data = split_dataset(load_dataset(training_data_path))

    promotion_result = validate_and_promote(
        candidate_version=candidate_version,
        current_version=(
            str(current_version.version)
            if current_version is not None
            else None
        ),
        metric_name=metric_name,
        evaluation_data=validation_data,
    )

    return SelfHealingResult(
        training=training_result,
        promotion=promotion_result,
    )
