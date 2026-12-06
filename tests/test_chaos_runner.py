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
