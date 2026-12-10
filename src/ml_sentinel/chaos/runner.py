from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ml_sentinel.control.canary import CanaryResult, evaluate_canary
from ml_sentinel.control.controller import (
    ControlDecision,
    ReliabilityController,
)
from ml_sentinel.data.generator import DataScenario, generate_data
from ml_sentinel.data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from ml_sentinel.monitoring.service import MonitoringSnapshot
from ml_sentinel.monitoring.signals import QualitySnapshot
from ml_sentinel.monitoring.service import collect_monitoring_snapshot


@dataclass(frozen=True)
class ChaosResult:
    """Result of an intentionally injected production failure."""

    scenario: DataScenario
    data: pd.DataFrame


def inject_data_drift(
    n_samples: int = 1000,
    seed: int | None = None,
) -> ChaosResult:
    """Generate production data with intentional distribution drift."""

    return inject_chaos_scenario(
        DataScenario.DRIFT,
        n_samples=n_samples,
        seed=seed,
    )


def inject_chaos_scenario(
    scenario: DataScenario,
    n_samples: int = 1000,
    seed: int | None = None,
) -> ChaosResult:
    """Generate synthetic data for a supported failure scenario."""

    if scenario == DataScenario.NORMAL:
        raise ValueError("The normal scenario does not inject a failure.")

    data = generate_data(
        n_samples=n_samples,
        scenario=scenario,
        seed=seed,
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    return ChaosResult(
        scenario=scenario,
        data=data,
    )


def run_drift_chaos(
    reference_data: pd.DataFrame,
    *,
    n_samples: int = 1000,
    seed: int | None = None,
    quality: QualitySnapshot | None = None,
    latency_ms: float | None = None,
    controller: ReliabilityController | None = None,
) -> ControlDecision:
    """Inject data drift and run it through the reliability control loop."""

    return run_chaos_scenario(
        reference_data,
        DataScenario.DRIFT,
        n_samples=n_samples,
        seed=seed,
        quality=quality,
        latency_ms=latency_ms,
        controller=controller,
    )


def run_chaos_scenario(
    reference_data: pd.DataFrame,
    scenario: DataScenario,
    *,
    n_samples: int = 1000,
    seed: int | None = None,
    quality: QualitySnapshot | None = None,
    latency_ms: float | None = None,
    controller: ReliabilityController | None = None,
    model: Any | None = None,
    model_age_days: float | None = None,
) -> ControlDecision:
    """Run one synthetic failure scenario through monitoring and control.

    When ``model`` is supplied and ``quality`` is not, prediction quality
    is measured by scoring the model against the scenario's labels.
    """

    chaos = inject_chaos_scenario(
        scenario,
        n_samples=n_samples,
        seed=seed,
    )

    return _run_control_loop(
        reference_data,
        chaos.data,
        quality=quality,
        latency_ms=latency_ms,
        controller=controller,
        model=model,
        model_age_days=model_age_days,
    )


def run_stale_model_chaos(
    reference_data: pd.DataFrame,
    *,
    model_age_days: float,
    max_model_age_days: float = 30.0,
    n_samples: int = 1000,
    seed: int | None = None,
    quality: QualitySnapshot | None = None,
    controller: ReliabilityController | None = None,
    model: Any | None = None,
) -> ControlDecision:
    """Send healthy traffic through the control loop with an aged model."""

    traffic = generate_data(
        n_samples=n_samples,
        scenario=DataScenario.NORMAL,
        seed=seed,
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    return _run_control_loop(
        reference_data,
        traffic,
        quality=quality,
        controller=controller,
        model=model,
        model_age_days=model_age_days,
        max_model_age_days=max_model_age_days,
    )


def _run_control_loop(
    reference_data: pd.DataFrame,
    data: pd.DataFrame,
    *,
    quality: QualitySnapshot | None = None,
    latency_ms: float | None = None,
    controller: ReliabilityController | None = None,
    model: Any | None = None,
    model_age_days: float | None = None,
    max_model_age_days: float = 30.0,
) -> ControlDecision:
    production_features = data[
        [column for column in reference_data.columns if column != "target"]
    ]

    if quality is not None:
        monitoring_quality = quality
    elif model is not None:
        monitoring_quality = score_chaos_quality(
            model,
            production_features,
            data[TARGET_COLUMN],
        )
    else:
        monitoring_quality = QualitySnapshot()

    snapshot = collect_monitoring_snapshot(
        reference_data=reference_data,
        production_data=production_features,
        quality=monitoring_quality,
        latency_ms=latency_ms,
        model_age_days=model_age_days,
        max_model_age_days=max_model_age_days,
    )

    reliability_controller = controller or ReliabilityController()

    return reliability_controller.monitor_and_act(snapshot)


def score_chaos_quality(
    model: Any,
    features: pd.DataFrame,
    target: pd.Series,
) -> QualitySnapshot:
    """Count correct predictions on rows with complete feature values."""

    complete_rows = features.notna().all(axis=1)
    if not complete_rows.any():
        return QualitySnapshot()

    predictions = model.predict(features[complete_rows])
    correct = int((predictions == target[complete_rows].to_numpy()).sum())

    return QualitySnapshot(
        correct=correct,
        incorrect=int(complete_rows.sum()) - correct,
    )


def build_bad_candidate(training_data: pd.DataFrame) -> Any:
    """Train a deliberately broken candidate on inverted labels."""

    from ml_sentinel.models.training import build_model

    return build_model().fit(
        training_data[FEATURE_COLUMNS],
        1 - training_data[TARGET_COLUMN],
    )


def run_canary_chaos(
    production_model: Any,
    candidate_model: Any,
    *,
    candidate_version: str = "chaos-candidate",
    n_samples: int = 1000,
    seed: int | None = None,
    threshold: float = 0.0,
) -> CanaryResult:
    """Compare two models on the same labeled synthetic traffic.

    Both models are scored on normal production data and their accuracies
    are passed to canary evaluation. No model is registered or promoted.
    """

    traffic = generate_data(
        n_samples=n_samples,
        scenario=DataScenario.NORMAL,
        seed=seed,
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    features = traffic[FEATURE_COLUMNS]
    target = traffic[TARGET_COLUMN]

    candidate_quality = score_chaos_quality(candidate_model, features, target)
    baseline_quality = score_chaos_quality(production_model, features, target)

    if candidate_quality.accuracy is None or baseline_quality.accuracy is None:
        raise ValueError("Canary chaos requires scorable traffic.")

    return evaluate_canary(
        candidate_version=candidate_version,
        candidate_metric=candidate_quality.accuracy,
        baseline_metric=baseline_quality.accuracy,
        threshold=threshold,
    )
