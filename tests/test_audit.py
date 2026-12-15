import json

from ml_sentinel.control.actions import ActionResult
from ml_sentinel.monitoring.audit import record_decision
from ml_sentinel.policy.engine import PolicyAction, ReliabilitySignals


def test_record_decision_creates_jsonl_event(tmp_path):
    log_path = tmp_path / "decisions.jsonl"

    signals = ReliabilitySignals(
        model_quality=0.45,
        quality_threshold=0.55,
        quality_correct_count=45,
        quality_incorrect_count=55,
        latency_ms=120.0,
        latency_threshold_ms=250.0,
        drift_detected=True,
        prediction_drift_detected=True,
        prediction_drift_score=0.24,
        prediction_drift_threshold=0.1,
        drifted_feature_count=2,
        total_feature_count=4,
        feature_drift_share=0.5,
        feature_drift_threshold=0.15,
        drift_share_threshold=0.75,
        feature_drift={
            "temperature": {
                "drift_score": 0.3,
                "drift_detected": True,
                "drift_threshold": 0.1,
            }
        },
        model_health_score=0.63,
    )

    result = ActionResult(
        action=PolicyAction.RETRAIN,
        status="DRY_RUN",
        message="Retraining workflow would be started.",
    )

    record_decision(
        signals,
        PolicyAction.RETRAIN,
        result,
        log_path,
        policy_reason="model_quality_below_threshold",
    )

    assert log_path.exists()

    event = json.loads(log_path.read_text())

    assert event["action"] == "RETRAIN"
    assert event["policy_reason"] == "model_quality_below_threshold"
    assert event["status"] == "DRY_RUN"
    assert event["signals"]["model_quality"] == 0.45
    assert event["signals"]["quality_threshold"] == 0.55
    assert event["signals"]["quality_correct_count"] == 45
    assert event["signals"]["quality_incorrect_count"] == 55
    assert event["signals"]["latency_ms"] == 120.0
    assert event["signals"]["latency_threshold_ms"] == 250.0
    assert event["signals"]["drift_detected"] is True
    assert event["signals"]["prediction_drift_detected"] is True
    assert event["signals"]["prediction_drift_score"] == 0.24
    assert event["signals"]["prediction_drift_threshold"] == 0.1
    assert event["signals"]["drifted_feature_count"] == 2
    assert event["signals"]["total_feature_count"] == 4
    assert event["signals"]["feature_drift_share"] == 0.5
    assert event["signals"]["feature_drift_threshold"] == 0.15
    assert event["signals"]["drift_share_threshold"] == 0.75
    assert event["signals"]["feature_drift"] == {
        "temperature": {
            "drift_score": 0.3,
            "drift_detected": True,
            "drift_threshold": 0.1,
        }
    }
    assert event["signals"]["model_health_score"] == 0.63
    assert "timestamp" in event


def test_record_decision_appends_events(tmp_path):
    log_path = tmp_path / "decisions.jsonl"

    signals = ReliabilitySignals()

    result = ActionResult(
        action=PolicyAction.KEEP,
        status="NO_OP",
        message="Current model remains active.",
    )

    record_decision(signals, PolicyAction.KEEP, result, log_path)
    record_decision(signals, PolicyAction.KEEP, result, log_path)

    lines = log_path.read_text().splitlines()

    assert len(lines) == 2
    event_signals = json.loads(lines[0])["signals"]
    assert event_signals["model_health_score"] is None
    assert event_signals["quality_threshold"] == 0.60
    assert event_signals["latency_threshold_ms"] == 500.0


def test_record_decision_includes_model_age(tmp_path):
    log_path = tmp_path / "decisions.jsonl"

    record_decision(
        ReliabilitySignals(model_age_days=45.0, max_model_age_days=30.0),
        PolicyAction.RETRAIN,
        ActionResult(
            action=PolicyAction.RETRAIN,
            status="DRY_RUN",
            message="Retraining workflow would be started.",
        ),
        log_path,
        policy_reason="model_age_above_threshold",
    )

    event = json.loads(log_path.read_text().splitlines()[0])

    assert event["signals"]["model_age_days"] == 45.0
    assert event["signals"]["max_model_age_days"] == 30.0


def test_record_decision_includes_trigger(tmp_path):
    log_path = tmp_path / "decisions.jsonl"
    result = ActionResult(
        action=PolicyAction.KEEP,
        status="NO_OP",
        message="Current model remains active.",
    )

    record_decision(
        ReliabilitySignals(),
        PolicyAction.KEEP,
        result,
        log_path,
        trigger="scheduled",
    )
    record_decision(ReliabilitySignals(), PolicyAction.KEEP, result, log_path)

    events = [json.loads(line) for line in log_path.read_text().splitlines()]

    assert [event["trigger"] for event in events] == ["scheduled", None]

