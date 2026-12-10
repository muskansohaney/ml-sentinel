import pytest

from ml_sentinel.policy.engine import (
    PolicyAction,
    ReliabilitySignals,
    evaluate_policy,
    evaluate_policy_with_reason,
)


def test_healthy_system_keeps_current_model():
    signals = ReliabilitySignals()

    action = evaluate_policy(signals)

    assert action == PolicyAction.KEEP


def test_data_drift_triggers_retraining():
    signals = ReliabilitySignals(
        drift_detected=True,
        drifted_feature_count=3,
        total_feature_count=4,
    )

    action = evaluate_policy(signals)

    assert action == PolicyAction.RETRAIN


def test_poor_model_quality_triggers_retraining():
    signals = ReliabilitySignals(
        model_quality=0.55,
        quality_threshold=0.60,
    )

    action = evaluate_policy(signals)

    assert action == PolicyAction.RETRAIN


def test_high_latency_triggers_rollback():
    signals = ReliabilitySignals(
        latency_ms=750.0,
        latency_threshold_ms=500.0,
    )

    action = evaluate_policy(signals)

    assert action == PolicyAction.ROLLBACK


def test_latency_at_threshold_is_allowed():
    signals = ReliabilitySignals(
        latency_ms=500.0,
        latency_threshold_ms=500.0,
    )

    action = evaluate_policy(signals)

    assert action == PolicyAction.KEEP


def test_policy_prioritizes_rollback_over_retraining():
    signals = ReliabilitySignals(
        drift_detected=True,
        model_quality=0.40,
        latency_ms=800.0,
    )

    action = evaluate_policy(signals)

    assert action == PolicyAction.ROLLBACK


def test_policy_reason_identifies_latency_quality_and_drift_triggers():
    cases = (
        (
            ReliabilitySignals(latency_ms=600.0),
            PolicyAction.ROLLBACK,
            "latency_above_threshold",
        ),
        (
            ReliabilitySignals(model_quality=0.4),
            PolicyAction.RETRAIN,
            "model_quality_below_threshold",
        ),
        (
            ReliabilitySignals(drift_detected=True, drifted_feature_count=2),
            PolicyAction.RETRAIN,
            "feature_drift_detected",
        ),
        (
            ReliabilitySignals(
                drift_detected=True,
                prediction_drift_detected=True,
            ),
            PolicyAction.RETRAIN,
            "prediction_drift_detected",
        ),
        (
            ReliabilitySignals(
                drift_detected=True,
                prediction_drift_detected=True,
                drifted_feature_count=2,
                feature_drift_share=0.5,
                drift_share_threshold=0.5,
            ),
            PolicyAction.RETRAIN,
            "feature_and_prediction_drift_detected",
        ),
        (
            ReliabilitySignals(
                drift_detected=True,
                prediction_drift_detected=True,
                drifted_feature_count=1,
                feature_drift_share=0.25,
                drift_share_threshold=0.5,
            ),
            PolicyAction.RETRAIN,
            "prediction_drift_detected",
        ),
        (
            ReliabilitySignals(),
            PolicyAction.KEEP,
            "no_reliability_threshold_breached",
        ),
    )

    for signals, expected_action, expected_reason in cases:
        assert evaluate_policy_with_reason(signals) == (
            expected_action,
            expected_reason,
        )

from datetime import datetime, timezone

from ml_sentinel.data.generator import DataScenario, generate_data
from ml_sentinel.drift.detector import detect_drift
def test_drift_detector_triggers_policy_retraining():
    start_time = datetime(
        2026,
        1,
        1,
        tzinfo=timezone.utc,
    )

    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=42,
        start_time=start_time,
    )

    production = generate_data(
        n_samples=1000,
        scenario=DataScenario.DRIFT,
        seed=43,
        start_time=start_time,
    )

    drift_result = detect_drift(
        reference,
        production,
    )

    signals = ReliabilitySignals(
        drift_detected=drift_result["drift_detected"],
        drifted_feature_count=drift_result["drifted_feature_count"],
        total_feature_count=drift_result["total_feature_count"],
    )

    action = evaluate_policy(signals)

    assert drift_result["drift_detected"] is True
    assert action == PolicyAction.RETRAIN

def test_normal_data_keeps_current_model():
    start_time = datetime(
        2026,
        1,
        1,
        tzinfo=timezone.utc,
    )

    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=42,
        start_time=start_time,
    )

    production = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=43,
        start_time=start_time,
    )

    drift_result = detect_drift(
        reference,
        production,
    )

    signals = ReliabilitySignals(
        drift_detected=drift_result["drift_detected"],
        drifted_feature_count=drift_result["drifted_feature_count"],
        total_feature_count=drift_result["total_feature_count"],
    )

    action = evaluate_policy(signals)

    assert drift_result["drift_detected"] is False
    assert action == PolicyAction.KEEP

@pytest.mark.parametrize(
    ("drifted_feature_count", "expected_action", "expected_reason"),
    [
        (0, PolicyAction.RETRAIN, "model_quality_below_threshold"),
        (1, PolicyAction.BLOCK_DEPLOYMENT, "suspected_training_serving_skew"),
        (2, PolicyAction.RETRAIN, "model_quality_below_threshold"),
        (4, PolicyAction.RETRAIN, "model_quality_below_threshold"),
    ],
)
def test_low_quality_with_isolated_feature_drift_suggests_skew(
    drifted_feature_count,
    expected_action,
    expected_reason,
):
    signals = ReliabilitySignals(
        model_quality=0.40,
        drift_detected=drifted_feature_count >= 2,
        drifted_feature_count=drifted_feature_count,
        total_feature_count=4,
    )

    assert evaluate_policy_with_reason(signals) == (
        expected_action,
        expected_reason,
    )


def test_isolated_feature_drift_without_quality_drop_keeps_model():
    signals = ReliabilitySignals(
        model_quality=0.80,
        drifted_feature_count=1,
        total_feature_count=4,
    )

    assert evaluate_policy_with_reason(signals) == (
        PolicyAction.KEEP,
        "no_reliability_threshold_breached",
    )


def test_latency_rollback_takes_priority_over_suspected_skew():
    signals = ReliabilitySignals(
        model_quality=0.40,
        drifted_feature_count=1,
        total_feature_count=4,
        latency_ms=800.0,
    )

    assert evaluate_policy(signals) == PolicyAction.ROLLBACK


@pytest.mark.parametrize(
    ("model_age_days", "expected_action", "expected_reason"),
    [
        (None, PolicyAction.KEEP, "no_reliability_threshold_breached"),
        (30.0, PolicyAction.KEEP, "no_reliability_threshold_breached"),
        (45.0, PolicyAction.RETRAIN, "model_age_above_threshold"),
    ],
)
def test_model_age_above_threshold_triggers_retraining(
    model_age_days,
    expected_action,
    expected_reason,
):
    signals = ReliabilitySignals(model_age_days=model_age_days)

    assert evaluate_policy_with_reason(signals) == (
        expected_action,
        expected_reason,
    )


def test_model_age_threshold_is_configurable():
    signals = ReliabilitySignals(model_age_days=10.0, max_model_age_days=7.0)

    assert evaluate_policy_with_reason(signals) == (
        PolicyAction.RETRAIN,
        "model_age_above_threshold",
    )


def test_other_signals_take_priority_over_model_age():
    stale_and_slow = ReliabilitySignals(model_age_days=90.0, latency_ms=800.0)
    stale_and_poor = ReliabilitySignals(model_age_days=90.0, model_quality=0.4)

    assert evaluate_policy(stale_and_slow) == PolicyAction.ROLLBACK
    assert evaluate_policy_with_reason(stale_and_poor)[1] == (
        "model_quality_below_threshold"
    )
