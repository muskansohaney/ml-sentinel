from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ml_sentinel.drift.detector import (
    PREDICTION_DRIFT_THRESHOLD,
    detect_drift,
    detect_prediction_drift,
)
from ml_sentinel.monitoring.signals import (
    QualitySnapshot,
    build_reliability_signals,
    calculate_model_health_score,
)
from ml_sentinel.policy.engine import ReliabilitySignals


@dataclass(frozen=True)
class MonitoringSnapshot:
    signals: ReliabilitySignals
    drifted_feature_count: int
    total_feature_count: int = 0
    drift_share: float = 0.0
    drift_share_threshold: float = 0.5
    feature_drift_threshold: float = 0.1
    feature_drift: dict[str, dict[str, float | bool | None]] = field(
        default_factory=dict
    )
    prediction_drift: dict[str, float | bool | None] = field(
        default_factory=dict
    )
    model_health_score: float | None = None


def collect_monitoring_snapshot(
    reference_data: pd.DataFrame,
    production_data: pd.DataFrame,
    quality: QualitySnapshot,
    *,
    latency_ms: float | None = None,
    latency_threshold_ms: float = 500.0,
    quality_threshold: float = 0.60,
    feature_drift_threshold: float = 0.1,
    drift_share_threshold: float = 0.5,
    reference_predictions: pd.Series | None = None,
    production_predictions: pd.Series | None = None,
    model_age_days: float | None = None,
    max_model_age_days: float = 30.0,
) -> MonitoringSnapshot:
    drift_result = detect_drift(
        reference_data=reference_data,
        production_data=production_data,
        feature_drift_threshold=feature_drift_threshold,
        drift_share_threshold=drift_share_threshold,
    )

    if reference_predictions is not None and production_predictions is not None:
        prediction_drift = detect_prediction_drift(
            reference_predictions,
            production_predictions,
        )
    else:
        prediction_drift = {
            "drift_detected": False,
            "drift_score": None,
            "drift_threshold": PREDICTION_DRIFT_THRESHOLD,
        }
    combined_drift_detected = (
        bool(drift_result["drift_detected"])
        or bool(prediction_drift["drift_detected"])
    )

    model_health_score = calculate_model_health_score(
        model_quality=quality.accuracy,
        feature_drift_share=drift_result["drift_share"],
        prediction_drift_detected=bool(
            prediction_drift["drift_detected"]
        ),
        latency_ms=latency_ms,
        latency_threshold_ms=latency_threshold_ms,
        evaluated=True,
    )

    signals = build_reliability_signals(
        quality,
        drift_detected=combined_drift_detected,
        drifted_feature_count=drift_result["drifted_feature_count"],
        total_feature_count=drift_result["total_feature_count"],
        latency_ms=latency_ms,
        latency_threshold_ms=latency_threshold_ms,
        quality_threshold=quality_threshold,
        prediction_drift_detected=bool(
            prediction_drift["drift_detected"]
        ),
        prediction_drift_score=prediction_drift["drift_score"],
        prediction_drift_threshold=prediction_drift["drift_threshold"],
        feature_drift_share=drift_result["drift_share"],
        feature_drift_threshold=drift_result["feature_drift_threshold"],
        drift_share_threshold=drift_result["drift_share_threshold"],
        feature_drift=drift_result["features"],
        model_health_score=model_health_score,
        model_age_days=model_age_days,
        max_model_age_days=max_model_age_days,
    )

    return MonitoringSnapshot(
        signals=signals,
        drifted_feature_count=drift_result["drifted_feature_count"],
        total_feature_count=drift_result["total_feature_count"],
        drift_share=drift_result["drift_share"],
        drift_share_threshold=drift_result["drift_share_threshold"],
        feature_drift_threshold=drift_result["feature_drift_threshold"],
        feature_drift=drift_result["features"],
        prediction_drift=prediction_drift,
        model_health_score=model_health_score,
    )


def load_and_collect_monitoring_snapshot(
    reference_path: str | Path,
    production_path: str | Path,
    quality: QualitySnapshot,
    *,
    latency_ms: float | None = None,
    latency_threshold_ms: float = 500.0,
    quality_threshold: float = 0.60,
    feature_drift_threshold: float = 0.1,
    drift_share_threshold: float = 0.5,
) -> MonitoringSnapshot:
    reference_data = pd.read_csv(reference_path)
    production_data = pd.read_csv(production_path)

    return collect_monitoring_snapshot(
        reference_data,
        production_data,
        quality,
        latency_ms=latency_ms,
        latency_threshold_ms=latency_threshold_ms,
        quality_threshold=quality_threshold,
        feature_drift_threshold=feature_drift_threshold,
        drift_share_threshold=drift_share_threshold,
    )
