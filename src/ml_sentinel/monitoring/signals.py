from __future__ import annotations

from dataclasses import dataclass

from ml_sentinel.policy.engine import ReliabilitySignals


@dataclass(frozen=True)
class QualitySnapshot:
    """Production prediction quality counts."""

    correct: int = 0
    incorrect: int = 0

    @property
    def accuracy(self) -> float | None:
        total = self.correct + self.incorrect

        if total == 0:
            return None

        return self.correct / total


def build_reliability_signals(
    quality: QualitySnapshot,
    *,
    drift_detected: bool = False,
    drifted_feature_count: int = 0,
    total_feature_count: int = 0,
    latency_ms: float | None = None,
    latency_threshold_ms: float = 500.0,
    quality_threshold: float = 0.60,
    prediction_drift_detected: bool = False,
    prediction_drift_score: float | None = None,
    prediction_drift_threshold: float | None = None,
    feature_drift_share: float = 0.0,
    feature_drift_threshold: float = 0.1,
    drift_share_threshold: float = 0.5,
    feature_drift: dict[str, dict[str, float | bool | None]] | None = None,
    model_health_score: float | None = None,
    model_age_days: float | None = None,
    max_model_age_days: float = 30.0,
) -> ReliabilitySignals:
    """Convert monitoring observations into policy signals."""

    return ReliabilitySignals(
        drift_detected=drift_detected,
        prediction_drift_detected=prediction_drift_detected,
        prediction_drift_score=prediction_drift_score,
        prediction_drift_threshold=prediction_drift_threshold,
        drifted_feature_count=drifted_feature_count,
        total_feature_count=total_feature_count,
        feature_drift_share=feature_drift_share,
        feature_drift_threshold=feature_drift_threshold,
        drift_share_threshold=drift_share_threshold,
        feature_drift=feature_drift,
        latency_ms=latency_ms,
        latency_threshold_ms=latency_threshold_ms,
        model_quality=quality.accuracy,
        quality_threshold=quality_threshold,
        quality_correct_count=quality.correct,
        quality_incorrect_count=quality.incorrect,
        model_health_score=model_health_score,
        model_age_days=model_age_days,
        max_model_age_days=max_model_age_days,
    )


def calculate_model_health_score(
    *,
    model_quality: float | None,
    feature_drift_share: float,
    prediction_drift_detected: bool,
    latency_ms: float | None,
    latency_threshold_ms: float = 500.0,
    evaluated: bool,
) -> float | None:
    """Return a weighted 0-1 reliability score for evaluated observations."""

    if not evaluated:
        return None

    quality_component = (
        model_quality if model_quality is not None else 0.5
    )
    feature_component = max(
        0.0,
        1.0 - min(1.0, max(0.0, feature_drift_share)),
    )
    prediction_component = 0.0 if prediction_drift_detected else 1.0

    if latency_ms is None:
        latency_component = 0.5
    elif latency_ms <= latency_threshold_ms:
        latency_component = 1.0
    else:
        excess_share = (latency_ms - latency_threshold_ms) / (
            latency_threshold_ms
        )
        latency_component = max(0.0, 1.0 - excess_share)

    score = (
        0.40 * quality_component
        + 0.20 * feature_component
        + 0.15 * prediction_component
        + 0.25 * latency_component
    )
    return round(max(0.0, min(1.0, score)), 4)
