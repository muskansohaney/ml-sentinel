from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PolicyAction(str, Enum):
    """Actions that ML Sentinel can recommend."""

    KEEP = "KEEP"
    RETRAIN = "RETRAIN"
    BLOCK_DEPLOYMENT = "BLOCK_DEPLOYMENT"
    ROLLBACK = "ROLLBACK"


@dataclass(frozen=True)
class ReliabilitySignals:
    """Signals collected from the ML system."""

    drift_detected: bool = False
    prediction_drift_detected: bool = False
    prediction_drift_score: float | None = None
    prediction_drift_threshold: float | None = None
    drifted_feature_count: int = 0
    total_feature_count: int = 0
    feature_drift_share: float = 0.0
    feature_drift_threshold: float = 0.1
    drift_share_threshold: float = 0.5
    feature_drift: dict[str, dict[str, float | bool | None]] | None = None

    latency_ms: float | None = None
    latency_threshold_ms: float = 500.0

    model_quality: float | None = None
    quality_threshold: float = 0.60
    quality_correct_count: int = 0
    quality_incorrect_count: int = 0
    model_health_score: float | None = None

    model_age_days: float | None = None
    max_model_age_days: float = 30.0


def evaluate_policy(signals: ReliabilitySignals) -> PolicyAction:
    """Return the action selected for the supplied reliability signals."""

    action, _ = evaluate_policy_with_reason(signals)
    return action


def evaluate_policy_with_reason(
    signals: ReliabilitySignals,
) -> tuple[PolicyAction, str]:
    """Return the policy action and a stable reason code."""

    if (
        signals.latency_ms is not None
        and signals.latency_ms > signals.latency_threshold_ms
    ):
        return PolicyAction.ROLLBACK, "latency_above_threshold"

    if (
        signals.model_quality is not None
        and signals.model_quality < signals.quality_threshold
    ):
        if _suggests_training_serving_skew(signals):
            return (
                PolicyAction.BLOCK_DEPLOYMENT,
                "suspected_training_serving_skew",
            )
        return PolicyAction.RETRAIN, "model_quality_below_threshold"

    if signals.drift_detected:
        feature_drift_detected = (
            signals.feature_drift_share >= signals.drift_share_threshold
        )
        if (
            signals.prediction_drift_detected
            and feature_drift_detected
        ):
            return PolicyAction.RETRAIN, "feature_and_prediction_drift_detected"
        if signals.prediction_drift_detected:
            return PolicyAction.RETRAIN, "prediction_drift_detected"
        return PolicyAction.RETRAIN, "feature_drift_detected"

    if (
        signals.model_age_days is not None
        and signals.model_age_days > signals.max_model_age_days
    ):
        return PolicyAction.RETRAIN, "model_age_above_threshold"

    return PolicyAction.KEEP, "no_reliability_threshold_breached"


def _suggests_training_serving_skew(signals: ReliabilitySignals) -> bool:
    """Return whether degraded quality coincides with isolated feature drift.

    A pipeline fault usually affects a few features, while genuine
    population change tends to move most of them. Retraining on skewed
    inputs would hide the fault, so this pattern is treated as suspected
    skew. A real change in a single feature can produce the same pattern.
    """

    if signals.total_feature_count <= 0 or signals.drifted_feature_count <= 0:
        return False

    drifted_share = signals.drifted_feature_count / signals.total_feature_count
    return drifted_share < signals.drift_share_threshold
