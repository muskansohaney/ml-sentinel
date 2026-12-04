from ml_sentinel.monitoring.signals import (
    QualitySnapshot,
    build_reliability_signals,
    calculate_model_health_score,
)


def test_quality_snapshot_calculates_accuracy():
    quality = QualitySnapshot(correct=80, incorrect=20)

    assert quality.accuracy == 0.8


def test_quality_snapshot_without_predictions_returns_none():
    quality = QualitySnapshot()

    assert quality.accuracy is None


def test_build_reliability_signals():
    quality = QualitySnapshot(correct=75, incorrect=25)
    feature_drift = {
        "temperature": {
            "drift_score": 0.3,
            "drift_detected": True,
            "drift_threshold": 0.1,
        }
    }

    signals = build_reliability_signals(
        quality,
        drift_detected=True,
        drifted_feature_count=2,
        total_feature_count=4,
        latency_ms=120.0,
        prediction_drift_detected=True,
        prediction_drift_score=0.24,
        prediction_drift_threshold=0.1,
        feature_drift_share=0.5,
        feature_drift_threshold=0.15,
        drift_share_threshold=0.75,
        feature_drift=feature_drift,
    )

    assert signals.model_quality == 0.75
    assert signals.quality_correct_count == 75
    assert signals.quality_incorrect_count == 25
    assert signals.drift_detected is True
    assert signals.drifted_feature_count == 2
    assert signals.total_feature_count == 4
    assert signals.prediction_drift_detected is True
    assert signals.prediction_drift_score == 0.24
    assert signals.prediction_drift_threshold == 0.1
    assert signals.feature_drift_share == 0.5
    assert signals.feature_drift_threshold == 0.15
    assert signals.drift_share_threshold == 0.75
    assert signals.feature_drift == feature_drift
    assert signals.latency_ms == 120.0


def test_no_quality_data_is_preserved_as_none():
    signals = build_reliability_signals(
        QualitySnapshot(),
        latency_ms=100.0,
    )

    assert signals.model_quality is None


from ml_sentinel.policy.engine import PolicyAction, evaluate_policy


def test_poor_quality_triggers_retraining():
    signals = build_reliability_signals(
        QualitySnapshot(correct=50, incorrect=50),
    )

    assert evaluate_policy(signals) == PolicyAction.RETRAIN


def test_high_latency_triggers_rollback():
    signals = build_reliability_signals(
        QualitySnapshot(correct=90, incorrect=10),
        latency_ms=600.0,
    )

    assert evaluate_policy(signals) == PolicyAction.ROLLBACK


def test_drift_triggers_retraining():
    signals = build_reliability_signals(
        QualitySnapshot(correct=90, incorrect=10),
        drift_detected=True,
        drifted_feature_count=2,
        total_feature_count=4,
    )

    assert evaluate_policy(signals) == PolicyAction.RETRAIN


def test_healthy_signals_keep_model():
    signals = build_reliability_signals(
        QualitySnapshot(correct=90, incorrect=10),
        latency_ms=100.0,
    )

    assert evaluate_policy(signals) == PolicyAction.KEEP


def test_model_health_score_is_none_when_not_evaluated():
    score = calculate_model_health_score(
        model_quality=0.9,
        feature_drift_share=0.0,
        prediction_drift_detected=False,
        latency_ms=100.0,
        evaluated=False,
    )

    assert score is None


def test_model_health_score_reflects_quality_drift_and_latency():
    score = calculate_model_health_score(
        model_quality=0.8,
        feature_drift_share=0.5,
        prediction_drift_detected=True,
        latency_ms=1000.0,
        evaluated=True,
    )

    assert 0.0 <= score <= 1.0
    assert score < 0.5
