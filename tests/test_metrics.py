from prometheus_client import REGISTRY

from ml_sentinel.monitoring.metrics import (
    DRIFT_DETECTED,
    DRIFTED_FEATURE_COUNT,
    FEATURE_DRIFT_DETECTED,
    FEATURE_DRIFT_SCORE,
    MODEL_LATENCY_MS,
    MODEL_QUALITY,
    MONITORING_DRIFT_SHARE,
    MONITORING_EVALUATED,
    MONITORING_EVALUATION_TIMESTAMP,
    MONITORING_AVERAGE_LATENCY_MS,
    MONITORING_P95_LATENCY_MS,
    MODEL_HEALTH_SCORE,
    MONITORING_OBSERVATION_COUNT,
    MONITORING_QUALITY_OBSERVATION_COUNT,
    PREDICTION_COUNT,
    PREDICTION_ERRORS,
    PREDICTION_LATENCY,
    PREDICTION_DRIFT_DETECTED,
    PREDICTION_DRIFT_SCORE,
    QUALITY_COUNT,
    RELIABILITY_ACTION,
)


def test_prediction_metrics_are_registered():
    assert PREDICTION_COUNT is not None
    assert PREDICTION_LATENCY is not None
    assert PREDICTION_ERRORS is not None
    assert QUALITY_COUNT is not None
    assert PREDICTION_DRIFT_SCORE is not None
    assert PREDICTION_DRIFT_DETECTED is not None


def test_reliability_metrics_are_registered():
    assert DRIFT_DETECTED is not None
    assert DRIFTED_FEATURE_COUNT is not None
    assert FEATURE_DRIFT_SCORE is not None
    assert FEATURE_DRIFT_DETECTED is not None
    assert MODEL_QUALITY is not None
    assert MODEL_LATENCY_MS is not None
    assert RELIABILITY_ACTION is not None
    assert MONITORING_OBSERVATION_COUNT is not None
    assert MONITORING_QUALITY_OBSERVATION_COUNT is not None
    assert MONITORING_DRIFT_SHARE is not None
    assert MONITORING_EVALUATED is not None
    assert MONITORING_EVALUATION_TIMESTAMP is not None
    assert MONITORING_AVERAGE_LATENCY_MS is not None
    assert MONITORING_P95_LATENCY_MS is not None
    assert MODEL_HEALTH_SCORE is not None


def test_reliability_metrics_can_record_values():
    DRIFT_DETECTED.set(1)
    DRIFTED_FEATURE_COUNT.set(2)
    MODEL_QUALITY.set(0.82)
    MODEL_LATENCY_MS.set(125.5)

    RELIABILITY_ACTION.labels(
        action="RETRAIN",
    ).set(1)

    assert DRIFT_DETECTED._value.get() == 1
    assert DRIFTED_FEATURE_COUNT._value.get() == 2
    assert MODEL_QUALITY._value.get() == 0.82
    assert MODEL_LATENCY_MS._value.get() == 125.5
    assert (
        RELIABILITY_ACTION.labels(
            action="RETRAIN",
        )._value.get()
        == 1
    )


def test_prometheus_registry_contains_reliability_metrics():
    metric_names = {
        metric.name
        for metric in REGISTRY.collect()
    }

    assert "ml_sentinel_drift_detected" in metric_names
    assert "ml_sentinel_drifted_feature_count" in metric_names
    assert "ml_sentinel_feature_drift_score" in metric_names
    assert "ml_sentinel_feature_drift_detected" in metric_names
    assert "ml_sentinel_model_quality" in metric_names
    assert "ml_sentinel_model_latency_ms" in metric_names
    assert "ml_sentinel_reliability_action" in metric_names
    assert "ml_sentinel_monitoring_observation_count" in metric_names
    assert "ml_sentinel_monitoring_quality_observation_count" in metric_names
    assert "ml_sentinel_monitoring_drift_share" in metric_names
    assert "ml_sentinel_monitoring_evaluated" in metric_names
    assert (
        "ml_sentinel_monitoring_last_evaluation_timestamp_seconds"
        in metric_names
    )
    assert "ml_sentinel_prediction_drift_score" in metric_names
    assert "ml_sentinel_prediction_drift_detected" in metric_names
    assert "ml_sentinel_monitoring_average_latency_ms" in metric_names
    assert "ml_sentinel_monitoring_p95_latency_ms" in metric_names
    assert "ml_sentinel_model_health_score" in metric_names
