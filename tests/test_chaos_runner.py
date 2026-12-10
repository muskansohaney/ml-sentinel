import pandas as pd
from ml_sentinel.control.actions import ActionResult
from ml_sentinel.control.controller import ReliabilityController
from ml_sentinel.policy.engine import PolicyAction
from ml_sentinel.chaos.runner import (
    ChaosResult,
    inject_data_drift,
    inject_chaos_scenario,
    run_chaos_scenario,
    run_drift_chaos,
)
from ml_sentinel.data.generator import DataScenario, generate_data


def test_inject_data_drift_returns_chaos_result():
    result = inject_data_drift(
        n_samples=100,
        seed=42,
    )

    assert isinstance(result, ChaosResult)
    assert result.scenario == DataScenario.DRIFT


def test_inject_data_drift_returns_expected_shape():
    result = inject_data_drift(
        n_samples=100,
        seed=42,
    )

    assert result.data.shape == (100, 6)


def test_inject_data_drift_returns_expected_columns():
    result = inject_data_drift(
        n_samples=100,
        seed=42,
    )

    expected_columns = {
        "timestamp",
        "temperature",
        "pressure",
        "vibration",
        "load",
        "target",
    }

    assert set(result.data.columns) == expected_columns


def test_inject_data_drift_is_reproducible():
    first = inject_data_drift(
        n_samples=100,
        seed=42,
    )

    second = inject_data_drift(
        n_samples=100,
        seed=42,
    )

    pd.testing.assert_frame_equal(
        first.data,
        second.data,
    )


def test_inject_chaos_scenario_rejects_normal_data():
    import pytest

    with pytest.raises(ValueError, match="does not inject a failure"):
        inject_chaos_scenario(DataScenario.NORMAL, n_samples=10, seed=42)


def test_inject_chaos_scenario_preserves_requested_scenario():
    result = inject_chaos_scenario(
        DataScenario.SPIKE,
        n_samples=100,
        seed=42,
    )

    assert result.scenario == DataScenario.SPIKE
    assert result.data.shape == (100, 6)
class FakeExecutor:
    def execute(self, action):
        return ActionResult(
            action=action,
            status="TEST",
            message="test action executed",
        )


def test_run_drift_chaos_triggers_retraining():
    reference = pd.DataFrame(
        {
            "temperature": [50, 51, 49, 50, 52],
            "pressure": [100, 101, 99, 100, 102],
            "vibration": [0.5, 0.51, 0.49, 0.5, 0.52],
            "load": [50, 51, 49, 50, 52],
            "target": [0, 1, 0, 1, 0],
        }
    )

    controller = ReliabilityController(
        executor=FakeExecutor(),
    )

    decision = run_drift_chaos(
        reference_data=reference,
        n_samples=100,
        seed=42,
        controller=controller,
    )

    assert decision.action == PolicyAction.RETRAIN
    assert decision.result.status == "TEST"


def make_reference_data():
    return pd.DataFrame(
        {
            "temperature": [50, 51, 49, 50, 52],
            "pressure": [100, 101, 99, 100, 102],
            "vibration": [0.5, 0.51, 0.49, 0.5, 0.52],
            "load": [50, 51, 49, 50, 52],
            "target": [0, 1, 0, 1, 0],
        }
    )


def test_synthetic_scenarios_flow_through_control_loop():
    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=10,
    ).drop(columns=["timestamp", "target"])

    expected_actions = {
        DataScenario.SPIKE: PolicyAction.RETRAIN,
        DataScenario.SHIFT: PolicyAction.RETRAIN,
        DataScenario.CORRUPTION: PolicyAction.KEEP,
    }
    for scenario, expected_action in expected_actions.items():
        controller = ReliabilityController(executor=FakeExecutor())
        decision = run_chaos_scenario(
            reference_data=reference,
            scenario=scenario,
            n_samples=1000,
            seed=42,
            controller=controller,
        )

        assert decision.action == expected_action
        assert decision.result.status == "TEST"


def test_latency_scenario_signal_triggers_rollback():
    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=10,
    ).drop(columns=["timestamp", "target"])
    decision = run_chaos_scenario(
        reference_data=reference,
        scenario=DataScenario.SHIFT,
        n_samples=1000,
        seed=42,
        latency_ms=750.0,
        controller=ReliabilityController(executor=FakeExecutor()),
    )

    assert decision.action == PolicyAction.ROLLBACK


def test_concept_drift_is_detected_through_model_quality():
    from ml_sentinel.models.training import build_model

    training = generate_data(
        n_samples=2000,
        scenario=DataScenario.NORMAL,
        seed=10,
    )
    features = ["temperature", "pressure", "vibration", "load"]
    model = build_model().fit(training[features], training["target"])
    reference = training[features]

    decision = run_chaos_scenario(
        reference_data=reference,
        scenario=DataScenario.CONCEPT_DRIFT,
        n_samples=1000,
        seed=42,
        model=model,
        controller=ReliabilityController(executor=FakeExecutor()),
    )

    assert decision.action == PolicyAction.RETRAIN
    assert decision.policy_reason == "model_quality_below_threshold"


def test_concept_drift_is_not_visible_to_feature_drift():
    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=10,
    ).drop(columns=["timestamp", "target"])

    decision = run_chaos_scenario(
        reference_data=reference,
        scenario=DataScenario.CONCEPT_DRIFT,
        n_samples=1000,
        seed=42,
        controller=ReliabilityController(executor=FakeExecutor()),
    )

    assert decision.action == PolicyAction.KEEP


def test_score_chaos_quality_skips_incomplete_rows():
    from ml_sentinel.chaos.runner import score_chaos_quality

    class ConstantModel:
        def predict(self, features):
            return [1] * len(features)

    features = pd.DataFrame({"a": [1.0, None, 3.0], "b": [1.0, 2.0, 3.0]})
    target = pd.Series([1, 1, 0])

    quality = score_chaos_quality(ConstantModel(), features, target)

    assert quality.correct == 1
    assert quality.incorrect == 1


def test_training_serving_skew_policy_outcomes():
    # Without labels, one skewed feature stays below the aggregate drift
    # threshold. With labels, degraded quality plus isolated feature drift
    # is treated as suspected skew instead of a retraining trigger.
    from ml_sentinel.models.training import build_model

    training = generate_data(
        n_samples=2000,
        scenario=DataScenario.NORMAL,
        seed=10,
    )
    features = ["temperature", "pressure", "vibration", "load"]
    model = build_model().fit(training[features], training["target"])

    without_model = run_chaos_scenario(
        reference_data=training[features],
        scenario=DataScenario.TRAINING_SERVING_SKEW,
        n_samples=1000,
        seed=42,
        controller=ReliabilityController(executor=FakeExecutor()),
    )
    with_model = run_chaos_scenario(
        reference_data=training[features],
        scenario=DataScenario.TRAINING_SERVING_SKEW,
        n_samples=1000,
        seed=42,
        model=model,
        controller=ReliabilityController(executor=FakeExecutor()),
    )

    assert without_model.action == PolicyAction.KEEP
    assert with_model.action == PolicyAction.BLOCK_DEPLOYMENT
    assert with_model.policy_reason == "suspected_training_serving_skew"


def test_training_serving_skew_drifts_the_skewed_feature():
    from ml_sentinel.monitoring.service import collect_monitoring_snapshot
    from ml_sentinel.monitoring.signals import QualitySnapshot

    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=10,
    ).drop(columns=["timestamp", "target"])
    skewed = inject_chaos_scenario(
        DataScenario.TRAINING_SERVING_SKEW,
        n_samples=1000,
        seed=42,
    ).data[reference.columns]

    snapshot = collect_monitoring_snapshot(
        reference_data=reference,
        production_data=skewed,
        quality=QualitySnapshot(),
    )

    assert snapshot.feature_drift["temperature"]["drift_detected"] is True
    assert snapshot.feature_drift["load"]["drift_detected"] is False
    assert snapshot.feature_drift["pressure"]["drift_detected"] is False


def _train_production_model(seed):
    from ml_sentinel.models.training import build_model

    training = generate_data(n_samples=2000, seed=seed)
    features = ["temperature", "pressure", "vibration", "load"]
    return training, build_model().fit(training[features], training["target"])


def test_canary_chaos_blocks_bad_candidate():
    from ml_sentinel.chaos.runner import build_bad_candidate, run_canary_chaos

    training, production_model = _train_production_model(10)

    result = run_canary_chaos(
        production_model,
        build_bad_candidate(training),
        seed=42,
    )

    assert result.decision == "BLOCK"
    assert result.candidate_metric < result.baseline_metric
    assert result.candidate_version == "chaos-candidate"


def test_canary_chaos_promotes_healthy_candidate_within_tolerance():
    from ml_sentinel.chaos.runner import run_canary_chaos

    _, production_model = _train_production_model(10)
    _, healthy_candidate = _train_production_model(11)

    result = run_canary_chaos(
        production_model,
        healthy_candidate,
        seed=42,
        threshold=0.02,
    )

    assert result.decision == "PROMOTE"



def test_stale_model_chaos_triggers_retraining_on_healthy_traffic():
    from ml_sentinel.chaos.runner import run_stale_model_chaos

    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=10,
    ).drop(columns=["timestamp", "target"])

    stale = run_stale_model_chaos(
        reference,
        model_age_days=45.0,
        seed=42,
        controller=ReliabilityController(executor=FakeExecutor()),
    )
    fresh = run_stale_model_chaos(
        reference,
        model_age_days=5.0,
        seed=42,
        controller=ReliabilityController(executor=FakeExecutor()),
    )

    assert stale.action == PolicyAction.RETRAIN
    assert stale.policy_reason == "model_age_above_threshold"
    assert fresh.action == PolicyAction.KEEP
